#!/usr/bin/env python3
"""
Pegasus workflow generator: Southern Resident Killer Whale (SRKW) call
detection over the Orcasound hydrophone network.

Per (hydrophone, time chunk):
  fetch_hls     anonymous pull of HLS .ts segments from s3://audio-orcasound-net
  hls_to_audio  ffmpeg decode -> UTC-aligned 60 s FLAC clips
  detect_srkw   OrcaHello SRKW detector v1 (ResNet50) -> raw per-window
                confidences + spectrograms of positive clips
  noise_psd     orcasound_noise PSD + broadband/ship/orca-band levels

Per hydrophone:
  site_summary  windows -> clip-level calls (upstream aggregation, optional
                per-site threshold) joined with the noise levels

Across hydrophones:
  aggregate_encounters  encounters, cross-site links, calls vs. ship noise,
                        realtime alerts
  generate_report       self-contained HTML report

Validation branch (Pod.Cast labelled test sets):
  fetch_podcast -> detect_podcast -> score_validation (AU-PRC + threshold sweep)

Modes:
  backfill  a fixed UTC range, split into --chunk-min chunks per hydrophone
  realtime  the most recent --lookback-min window, ending --delay-min ago
            (run from cron via realtime/run_realtime.sh)

Usage:
  ./workflow_generator.py --test
  ./workflow_generator.py --mode backfill --start 2024-11-02T00:00Z --end 2024-11-03T00:00Z
  ./workflow_generator.py --mode realtime --lookback-min 60 --delay-min 15
  ./workflow_generator.py --validation-only
"""

import argparse
import json
import logging
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from Pegasus.api import (
    Container,
    Directory,
    File,
    FileServer,
    Job,
    Operation,
    Properties,
    ReplicaCatalog,
    Site,
    SiteCatalog,
    Transformation,
    TransformationCatalog,
    Workflow,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("orca_detection")

CONTAINER_SIF = "Apptainer/OrcaDetection_Container.sif"
CONTAINER_DEF = "Apptainer/OrcaDetection_Container.def"

# Transformation names must never equal an output directory name: Pegasus
# stages the executable into the job CWD under the transformation's name.
# Output dirs here: fetch/ audio/ detections/ spectrograms/ noise/ sites/
# summary/ validation/ report/
TOOL_CONFIGS = {
    "fetch_hls":            {"memory": "1 GB", "cores": 1},
    "hls_to_audio":         {"memory": "2 GB", "cores": 1},
    "detect_srkw":          {"memory": "4 GB", "cores": 2},
    "noise_psd":            {"memory": "4 GB", "cores": 1},
    "site_summary":         {"memory": "2 GB", "cores": 1},
    "aggregate_encounters": {"memory": "2 GB", "cores": 1},
    "fetch_podcast":        {"memory": "1 GB", "cores": 1},
    "detect_podcast":       {"memory": "4 GB", "cores": 2},
    "score_validation":     {"memory": "2 GB", "cores": 1},
    "generate_report":      {"memory": "1 GB", "cores": 1},
}

# Known-answer windows from orcahello's tests/orch_configs (Pacific local time
# there; converted to UTC here). Bush Point is a confirmed positive, Point
# Robinson a confirmed negative.
# Default backfill when no --start/--end is given (e.g. a GUI launch with
# defaults): 8 h on 2024-11-02 over three hydrophones. That day has a confirmed
# SRKW pass, so a default run gives real encounters, cross-site links and
# noise. Validated against Orcasound listener reports (README, Validation).
DEFAULT_START, DEFAULT_END = "2024-11-02T12:00:00Z", "2024-11-02T20:00:00Z"
DEFAULT_HYDROPHONES = ["rpi_bush_point", "rpi_port_townsend", "rpi_sunset_bay"]
DEFAULT_RUN_TAG = "demo_20241102"

TEST_WINDOWS = [
    ("rpi_bush_point", "2024-11-02T16:40:00Z", "2024-11-02T17:10:00Z"),
    ("rpi_point_robinson", "2025-11-01T22:15:00Z", "2025-11-01T22:45:00Z"),
]

PODCAST_SETS = {
    # Small per-recording test sets (~95 + ~134 MB), the default.
    "OrcasoundLab09272017_Test": "labeled-data/detection/test/OrcasoundLab09272017_Test.tar.gz",
    "OS_SVeirs_07_05_2019_08_24_00": "labeled-data/detection/test/OS_SVeirs_07_05_2019_08_24_00.tar.gz",
}
PODCAST_FULL = {
    # Combined Pod.Cast rounds 1-3 test set (~1.08 GB), what orcaml --only_test uses.
    "PodCastAllRounds_123": "labeled-data/detection/train/TestDataLatest_PodCastAllRounds_123.tar.gz",
}


def parse_utc(s):
    """ISO-8601 -> Unix seconds. A naive timestamp is taken as UTC."""
    s = s.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        logger.warning(f"'{s}' has no timezone; assuming UTC")
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def utc_tag(epoch):
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y%m%dT%H%MZ")


def short(hyd):
    return hyd[4:] if hyd.startswith("rpi_") else hyd


class OrcaDetectionWorkflow:
    wf_name = "orca_detection"

    def __init__(self, args, dagfile="workflow.yml"):
        self.args = args
        self.dagfile = dagfile
        self.wf_dir = str(Path(__file__).parent.resolve())
        self.shared_scratch_dir = os.path.join(self.wf_dir, "scratch")
        self.local_storage_dir = os.path.join(self.wf_dir, "output", args.run_tag)
        self.sc = self.tc = self.rc = self.props = self.wf = None

    # ------------------------------------------------------------- catalogs
    def create_pegasus_properties(self):
        self.props = Properties()
        self.props["pegasus.transfer.threads"] = "16"
        # Cap concurrent S3 fetch jobs so a long backfill is polite to the
        # (free, Amazon-sponsored) open-data bucket.
        self.props["dagman.fetch.maxjobs"] = str(self.args.max_fetch_jobs)

    def create_sites_catalog(self, exec_site_name="compute"):
        self.sc = SiteCatalog()
        local = Site("local").add_directories(
            Directory(Directory.SHARED_SCRATCH, self.shared_scratch_dir).add_file_servers(
                FileServer("file://" + self.shared_scratch_dir, Operation.ALL)),
            Directory(Directory.LOCAL_STORAGE, self.local_storage_dir).add_file_servers(
                FileServer("file://" + self.local_storage_dir, Operation.ALL)),
        )
        exec_site = (Site(exec_site_name)
                     .add_condor_profile(universe="vanilla")
                     .add_pegasus_profile(style="condor"))
        self.sc.add_sites(local, exec_site)

    def _sif_url(self):
        path = self.args.sif or CONTAINER_SIF
        if not os.path.isabs(path):
            path = os.path.join(self.wf_dir, path)
        if not os.path.exists(path):
            logger.warning(f"Apptainer image not found at {path}; build it first with: "
                           f"apptainer build {path} {CONTAINER_DEF}")
        return "file://" + path

    def create_transformation_catalog(self, exec_site_name="compute"):
        self.tc = TransformationCatalog()
        # --unsquash: extract the SIF to a temporary sandbox instead of mounting
        # it with squashfuse, so jobs also run on hosts without /dev/fuse.
        # Costs ~15 s per job. It does not rescue OSPool glideins (e.g. a Studio
        # annex): jobs there run nested in the glidein's container, where the
        # TMPDIR Apptainer extracts into does not exist. So by default jobs are
        # kept off glideins (GLIDEIN_Site defined); --allow-glideins lifts that.
        container = Container("orca_detection_container", container_type=Container.SINGULARITY,
                              image=self._sif_url(), image_site="local",
                              arguments=self.args.container_args or None)
        self.tc.add_containers(container)
        for name, cfg in TOOL_CONFIGS.items():
            tx = Transformation(name, site=exec_site_name,
                                pfn=os.path.join(self.wf_dir, "bin", f"{name}.py"),
                                is_stageable=True, container=container)
            tx.add_pegasus_profile(memory=cfg["memory"], cores=cfg["cores"])
            if not self.args.allow_glideins:
                tx.add_condor_profile(requirements="(TARGET.GLIDEIN_Site =?= undefined)")
            self.tc.add_transformations(tx)

    def create_replica_catalog(self):
        self.rc = ReplicaCatalog()
        for lfn, rel in (("orca_common.py", "bin/orca_common.py"),
                         ("model_config.yaml", self.args.model_config)):
            path = rel if os.path.isabs(rel) else os.path.join(self.wf_dir, rel)
            self.rc.add_replica("local", lfn, "file://" + path)

    # ------------------------------------------------------------------ DAG
    def create_workflow(self, windows):
        a = self.args
        self.wf = Workflow(self.wf_name, infer_dependencies=True)
        self.common = File("orca_common.py")
        self.model_cfg = File("model_config.yaml")
        report_inputs = {}

        if not a.validation_only:
            report_inputs.update(self._detection_branch(windows))
        if a.validation:
            report_inputs.update(self._validation_branch())

        rep = File("report/orca_report.html")
        # Pegasus splits arguments on whitespace, so pass the tag, not a title.
        args = ["--run-tag", a.run_tag, "--output", rep]
        inputs = [self.common]
        for flag, f in report_inputs.items():
            if isinstance(f, list):
                for x in f:
                    args += [flag, x]
                inputs += f
            else:
                args += [flag, f]
                inputs.append(f)
        self.wf.add_jobs(
            Job("generate_report", _id="generate_report", node_label="generate_report")
            .add_args(*args).add_inputs(*inputs)
            .add_outputs(rep, stage_out=True, register_replica=False))

    def _detection_branch(self, windows):
        a = self.args
        per_site = {}
        for hyd, t0, t1 in windows:
            seg_files, bb_files = per_site.setdefault(hyd, ([], []))
            for c0 in range(t0, t1, a.chunk_min * 60):
                c1 = min(c0 + a.chunk_min * 60, t1)
                cid = f"{short(hyd)}_{utc_tag(c0)}"
                ts_tar = File(f"fetch/{cid}.tar")
                clip_tar = File(f"audio/{cid}.tar")
                segs = File(f"detections/{cid}_segments.csv")
                specs = File(f"spectrograms/{cid}.tar")

                self.wf.add_jobs(
                    Job("fetch_hls", _id=f"fetch_{cid}", node_label=f"fetch_{cid}")
                    .add_args("--hydrophone", hyd, "--start", str(c0), "--end", str(c1),
                              "--bucket", a.bucket, "--output", ts_tar)
                    .add_inputs(self.common)
                    .add_outputs(ts_tar, stage_out=False, register_replica=False)
                    .add_dagman_profile(retry="2", category="fetch")
                    .add_pegasus_profiles(label=cid),
                    Job("hls_to_audio", _id=f"decode_{cid}", node_label=f"decode_{cid}")
                    .add_args("--input", ts_tar, "--start", str(c0), "--end", str(c1),
                              "--clip-s", str(a.clip_s), "--output", clip_tar)
                    .add_inputs(ts_tar, self.common)
                    .add_outputs(clip_tar, stage_out=False, register_replica=False)
                    .add_dagman_profile(retry="1")
                    .add_pegasus_profiles(label=cid),
                    Job("detect_srkw", _id=f"detect_{cid}", node_label=f"detect_{cid}")
                    .add_args("--input", clip_tar, "--model-config", self.model_cfg,
                              "--threads", str(TOOL_CONFIGS["detect_srkw"]["cores"]),
                              "--segments", segs, "--spectrograms", specs)
                    .add_inputs(clip_tar, self.common, self.model_cfg)
                    .add_outputs(segs, specs, stage_out=True, register_replica=False)
                    .add_dagman_profile(retry="1")
                    .add_pegasus_profiles(label=cid),
                )
                seg_files.append(segs)

                if not a.skip_noise:
                    bb = File(f"noise/{cid}_broadband.parquet")
                    psd = File(f"noise/{cid}_psd.parquet")
                    self.wf.add_jobs(
                        Job("noise_psd", _id=f"noise_{cid}", node_label=f"noise_{cid}")
                        .add_args("--input", clip_tar, "--bands", str(a.noise_bands),
                                  "--broadband", bb, "--psd", psd)
                        .add_inputs(clip_tar, self.common)
                        .add_outputs(bb, psd, stage_out=True, register_replica=False)
                        .add_dagman_profile(retry="1")
                        .add_pegasus_profiles(label=cid))
                    bb_files.append(bb)

        clips_files, timelines = [], []
        for hyd, (seg_files, bb_files) in per_site.items():
            clips = File(f"sites/{hyd}_clips.csv")
            tl = File(f"sites/{hyd}_timeline.png")
            args = ["--hydrophone", hyd, "--model-config", self.model_cfg,
                    "--clips", clips, "--timeline", tl]
            for f in seg_files:
                args += ["--segments", f]
            for f in bb_files:
                args += ["--broadband", f]
            if hyd in a.site_thresholds:
                args += ["--global-threshold", str(a.site_thresholds[hyd])]
            self.wf.add_jobs(
                Job("site_summary", _id=f"site_{short(hyd)}", node_label=f"site_{short(hyd)}")
                .add_args(*args)
                .add_inputs(*seg_files, *bb_files, self.common, self.model_cfg)
                .add_outputs(clips, tl, stage_out=True, register_replica=False))
            clips_files.append(clips)
            timelines.append(tl)

        out = {k: File(f"summary/{v}") for k, v in [
            ("--encounters", "encounters.csv"), ("--links", "cross_site_links.csv"),
            ("--noise-effect", "noise_vs_detection.csv"), ("--swimlanes", "encounters_timeline.png"),
            ("--alerts", "alerts.json"), ("--summary", "summary.json")]}
        args = ["--clip-s", str(a.clip_s), "--gap-min", str(a.encounter_gap_min),
                "--link-window-h", str(a.link_window_h), "--mode", a.mode]
        if a.mode == "realtime":
            args += ["--alert-since", str(windows[0][1])]
        for f in clips_files:
            args += ["--clips", f]
        for flag, f in out.items():
            args += [flag, f]
        self.wf.add_jobs(
            Job("aggregate_encounters", _id="aggregate_encounters", node_label="aggregate_encounters")
            .add_args(*args).add_inputs(*clips_files, self.common)
            .add_outputs(*out.values(), stage_out=True, register_replica=False))

        rep = {k: out[k] for k in ("--summary", "--encounters", "--links", "--noise-effect", "--swimlanes")}
        rep["--timeline"] = timelines
        return rep

    def _validation_branch(self):
        a = self.args
        sets = PODCAST_FULL if a.validation_full else PODCAST_SETS
        subs, labels, durs = [], [], []
        for name, key in sets.items():
            tgz = File(f"validation/{name}.tar.gz")
            sub = File(f"validation/{name}_submission.tsv")
            lab = File(f"validation/{name}_labels.tsv")
            dur = File(f"validation/{name}_durations.tsv")
            self.wf.add_jobs(
                Job("fetch_podcast", _id=f"fetch_podcast_{name}", node_label=f"fetch_podcast_{name}")
                .add_args("--key", key, "--output", tgz)
                .add_inputs(self.common)
                .add_outputs(tgz, stage_out=False, register_replica=False)
                .add_dagman_profile(retry="2"),
                Job("detect_podcast", _id=f"detect_podcast_{name}", node_label=f"detect_podcast_{name}")
                .add_args("--input", tgz, "--dataset", name, "--model-config", self.model_cfg,
                          "--threads", str(TOOL_CONFIGS["detect_podcast"]["cores"]),
                          "--submission", sub, "--labels", lab, "--durations", dur)
                .add_inputs(tgz, self.common, self.model_cfg)
                .add_outputs(sub, lab, dur, stage_out=True, register_replica=False)
                .add_dagman_profile(retry="1"),
            )
            subs.append(sub)
            labels.append(lab)
            durs.append(dur)

        metrics = File("validation/metrics.tsv")
        sweep = File("validation/threshold_sweep.csv")
        pr = File("validation/pr_curves.png")
        args = ["--metrics", metrics, "--sweep", sweep, "--pr-plot", pr]
        for s, l, d in zip(subs, labels, durs):
            args += ["--submission", s, "--labels", l, "--durations", d]
        self.wf.add_jobs(
            Job("score_validation", _id="score_validation", node_label="score_validation")
            .add_args(*args).add_inputs(*subs, *labels, *durs, self.common)
            .add_outputs(metrics, sweep, pr, stage_out=True, register_replica=False))
        return {"--val-metrics": metrics, "--val-sweep": sweep, "--val-pr": pr}

    def write(self):
        if self.sc is not None:
            self.sc.write()
        self.props.write()
        self.rc.write()
        self.tc.write()
        self.wf.write(file=self.dagfile)


def resolve_windows(a, hydrophones):
    """Return [(hydrophone, start, end)] in Unix seconds, chunk-aligned."""
    if a.test:
        return [(h, parse_utc(s), parse_utc(e)) for h, s, e in TEST_WINDOWS]
    clip = a.clip_s
    if a.mode == "realtime":
        # Align the window END to a multiple of the window length (e.g. top of
        # the hour for 60 min), not just to a clip. Successive cron firings
        # then tile time with no gaps or overlaps, even when cron runs a few
        # minutes late.
        now = int(a.now) if a.now else int(time.time())
        step = a.lookback_min * 60
        end = (now - a.delay_min * 60) // step * step
        start = end - step
    else:
        start, end = parse_utc(a.start), parse_utc(a.end)
        start, end = start // clip * clip, int(math.ceil(end / clip) * clip)
    return [(h, start, end) for h in hydrophones]


def main():
    p = argparse.ArgumentParser(description="Orcasound SRKW detection workflow generator",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__.split("Usage:")[1])
    p.add_argument("-s", "--skip-sites-catalog", action="store_true")
    p.add_argument("-e", "--execution-site-name", default="compute")
    p.add_argument("-o", "--output", default="workflow.yml")
    p.add_argument("--allow-glideins", action="store_true",
                   help="let jobs match OSPool glideins (e.g. a Studio annex); by default they "
                        "are excluded because the container cannot start there")
    p.add_argument("--container-args", default="--unsquash",
                   help="extra apptainer exec arguments (default --unsquash, so hosts "
                        "without FUSE work; pass '' to mount the SIF directly)")
    p.add_argument("--sif", default=None, help=f"Apptainer image (default {CONTAINER_SIF})")

    g = p.add_argument_group("time window")
    g.add_argument("--mode", choices=["backfill", "realtime"], default="backfill")
    g.add_argument("--start", help="backfill start, ISO-8601 (UTC if no offset)")
    g.add_argument("--end", help="backfill end, ISO-8601 (UTC if no offset)")
    g.add_argument("--lookback-min", type=int, default=60, help="realtime window length")
    g.add_argument("--delay-min", type=int, default=15,
                   help="realtime: how far behind now the window ends (upload lag)")
    g.add_argument("--now", type=float, default=None, help=argparse.SUPPRESS)
    g.add_argument("--test", action="store_true",
                   help="known-answer smoke test: Bush Point positive + Point Robinson negative "
                        "(30 min each) and the small Pod.Cast validation sets")

    g = p.add_argument_group("data")
    g.add_argument("--hydrophones", nargs="+", default=None,
                   help="hydrophone ids (default: all in config/hydrophones.json)")
    g.add_argument("--hydrophones-file", default="config/hydrophones.json")
    g.add_argument("--bucket", default="audio-orcasound-net")
    g.add_argument("--chunk-min", type=int, default=60, help="minutes of audio per job chain")
    g.add_argument("--clip-s", type=int, default=60, help="clip length fed to the detector")
    g.add_argument("--max-fetch-jobs", type=int, default=16)

    g = p.add_argument_group("analysis")
    g.add_argument("--model-config", default="config/model_config.yaml")
    g.add_argument("--site-thresholds", nargs="*", default=[], metavar="HYD=TH",
                   help="per-site pred_global_threshold overrides, e.g. rpi_bush_point=0.7")
    g.add_argument("--encounter-gap-min", type=float, default=10.0)
    g.add_argument("--link-window-h", type=float, default=6.0)
    g.add_argument("--skip-noise", action="store_true", help="drop the ship-noise branch")
    g.add_argument("--noise-bands", type=int, default=3, choices=[1, 3, 6, 12, 24])

    g = p.add_argument_group("validation")
    g.add_argument("--validation", choices=["auto", "on", "off"], default="auto",
                   help="Pod.Cast AU-PRC branch; auto = on for backfill/test, off for realtime")
    g.add_argument("--validation-full", action="store_true",
                   help="use the combined ~1.1 GB Pod.Cast rounds 1-3 test set")
    g.add_argument("--validation-only", action="store_true", help="only the validation branch")
    g.add_argument("--run-tag", default=None, help="output subdirectory (default derived from window)")
    a = p.parse_args()

    # ---- validate before touching the Pegasus API
    wf_dir = str(Path(__file__).parent.resolve())
    if not a.test and not a.validation_only and a.mode == "backfill" and not (a.start and a.end):
        if a.start or a.end:
            p.error("backfill mode needs both --start and --end")
        # No window given (e.g. launched from a GUI with defaults): run the
        # validated demo backfill instead of failing.
        a.start, a.end = DEFAULT_START, DEFAULT_END
        a.hydrophones = a.hydrophones or DEFAULT_HYDROPHONES
        a.run_tag = a.run_tag or DEFAULT_RUN_TAG
        logger.warning(f"no --start/--end given; defaulting to the demo backfill "
                       f"{DEFAULT_START} to {DEFAULT_END} on {', '.join(a.hydrophones)}")
    if a.chunk_min * 60 % a.clip_s:
        p.error("--chunk-min must be a whole number of clips")
    if a.mode == "realtime" and a.lookback_min * 60 % a.clip_s:
        p.error("--lookback-min must be a whole number of clips")
    hf = a.hydrophones_file if os.path.isabs(a.hydrophones_file) else os.path.join(wf_dir, a.hydrophones_file)
    with open(hf) as fh:
        known = {h["id"]: h for h in json.load(fh)["hydrophones"]}
    hydrophones = a.hydrophones or [h for h, v in known.items() if v.get("default", True)]
    unknown = [h for h in hydrophones if h not in known]
    if unknown:
        logger.warning(f"hydrophones not in {a.hydrophones_file} (will still try): {unknown}")
    try:
        a.site_thresholds = {k: float(v) for k, v in (s.split("=", 1) for s in a.site_thresholds)}
    except ValueError:
        p.error("--site-thresholds entries must look like rpi_bush_point=0.7")

    a.validation = (a.validation == "on" or a.validation_only
                    or (a.validation == "auto" and (a.mode == "backfill" or a.test)))
    windows = [] if a.validation_only else resolve_windows(a, hydrophones)
    if windows and any(t1 <= t0 for _, t0, t1 in windows):
        p.error("empty time window")
    if a.test:
        a.chunk_min = 30
    if not a.run_tag:
        if a.validation_only:
            a.run_tag = "validation"
        elif a.test:
            a.run_tag = "test"
        else:
            a.run_tag = f"{a.mode}_{utc_tag(windows[0][1])}_{utc_tag(windows[0][2])}"
    if not re.fullmatch(r"[A-Za-z0-9._-]+", a.run_tag):
        p.error("--run-tag may contain only letters, digits, '.', '_' and '-'")

    n_chunks = sum(math.ceil((t1 - t0) / (a.chunk_min * 60)) for _, t0, t1 in windows)
    logger.info("=" * 64)
    logger.info(f"ORCA DETECTION WORKFLOW  mode={a.mode}  run_tag={a.run_tag}")
    for h, t0, t1 in windows:
        logger.info(f"  {h:22s} {utc_tag(t0)} -> {utc_tag(t1)}")
    logger.info(f"  chunks={n_chunks} x {a.chunk_min} min  noise={'off' if a.skip_noise else 'on'}  "
                f"validation={'full' if a.validation and a.validation_full else a.validation}")
    logger.info("=" * 64)

    w = OrcaDetectionWorkflow(a, dagfile=a.output)
    w.create_pegasus_properties()
    if not a.skip_sites_catalog:
        w.create_sites_catalog(a.execution_site_name)
    w.create_transformation_catalog(a.execution_site_name)
    w.create_replica_catalog()
    w.create_workflow(windows)
    w.write()
    logger.info(f"Workflow written to {a.output} ({len(w.wf.jobs)} jobs); outputs -> {w.local_storage_dir}")
    logger.info(f"Submit: pegasus-plan --submit -s {a.execution_site_name} -o local {a.output}")


if __name__ == "__main__":
    sys.exit(main())
