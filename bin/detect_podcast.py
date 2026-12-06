#!/usr/bin/env python3
"""Run the detector on one Pod.Cast labelled test set.

Writes the three inputs score_validation needs, in the upstream ModelEvaluation
formats:
  submission TSV: wav_filename, start_time_s, duration_s, confidence
                  (raw window probabilities, no thresholding, as the
                  ModelEvaluation README requires)
  labels TSV:     wav_filename, start_time_s, duration_s, dataset
  durations TSV:  wav_filename, duration_s

Only wavs listed in test.tsv are scored, which matches upstream score.py.
"""

import argparse
import logging
import os
import sys
import tempfile

import pandas as pd
import soundfile as sf

sys.path.insert(0, os.getcwd())
import orca_common as oc  # noqa: E402

logger = logging.getLogger("detect_podcast")


def locate(root):
    """Find test.tsv and its sibling wav/ dir inside this job's own extraction."""
    for dirpath, _, files in os.walk(root):
        if "test.tsv" in files and os.path.isdir(os.path.join(dirpath, "wav")):
            return os.path.join(dirpath, "test.tsv"), os.path.join(dirpath, "wav")
    raise FileNotFoundError("no test.tsv with a wav/ sibling in archive")


def main():
    oc.setup_logging()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", required=True, help="Pod.Cast test-set tar.gz")
    p.add_argument("--dataset", required=True, help="dataset name if test.tsv has none")
    p.add_argument("--model-config", required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--submission", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--durations", required=True)
    a = p.parse_args()

    if os.path.getsize(a.input) == 0:
        logger.error(f"{a.input} is empty (upstream download failed)")
        sys.exit(1)

    with tempfile.TemporaryDirectory() as tmp:
        tsv, wav_dir = locate(oc.extract_tar(a.input, os.path.join(tmp, "x")))
        gt = pd.read_csv(tsv, sep="\t")
        gt = gt.loc[:, ~gt.columns.str.startswith("Unnamed")]
        if "dataset" not in gt.columns:
            gt["dataset"] = a.dataset
        wavs = sorted(gt["wav_filename"].unique())
        logger.info(f"{a.dataset}: {len(gt)} labelled calls in {len(wavs)} wav files")

        model, inf_cfg, _ = oc.load_detector(a.model_config, threads=a.threads)
        sub, dur = [], []
        for w in wavs:
            path = os.path.join(wav_dir, w)
            if not os.path.exists(path):
                logger.warning(f"missing wav {w}")
                continue
            dur.append({"wav_filename": w, "duration_s": sf.info(path).duration})
            res = model.detect_srkw_from_file(path, config=inf_cfg)
            sub += [{"wav_filename": w, "start_time_s": round(s.start_time_s, 3),
                     "duration_s": round(s.duration_s, 3), "confidence": round(float(s.confidence), 5)}
                    for s in res.segment_predictions]

    for path in (a.submission, a.labels, a.durations):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pd.DataFrame(sub, columns=["wav_filename", "start_time_s", "duration_s", "confidence"]) \
        .to_csv(a.submission, sep="\t", index=False)
    gt[["wav_filename", "start_time_s", "duration_s", "dataset"]].to_csv(a.labels, sep="\t", index=False)
    pd.DataFrame(dur).to_csv(a.durations, sep="\t", index=False)
    logger.info(f"Wrote {a.submission} ({len(sub)} windows over {len(dur)} files)")


if __name__ == "__main__":
    main()
