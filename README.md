# Orca Detection Workflow

A Pegasus workflow that detects Southern Resident Killer Whale (SRKW) calls
across the [Orcasound](https://www.orcasound.net/) hydrophone network. It
relates the detections to ship noise and scores the detector against labelled
data.

It combines two Orcasound projects into one workflow:

- **[orcahello](https://github.com/orcasound/orcahello)**: the OrcaHello SRKW
  detector v1, a ResNet50 on mel spectrograms
  ([HF model](https://huggingface.co/orcasound/orcahello-srkw-detector-v1)),
  and its evaluation methodology.
- **[orca-action-workflow](https://github.com/orcasound/orca-action-workflow)** /
  **[ambient-sound-analysis](https://github.com/orcasound/ambient-sound-analysis)**:
  HLS processing and the `orcasound_noise` PSD and broadband computation.

Upstream, OrcaHello does live inference with one container per hydrophone,
polling every 60 s. The noise products come from separate GitHub Actions cron
jobs that handle one hydrophone and one timestamp per run. This workflow
spreads both over every hydrophone and time chunk, in one of two modes:

- **backfill**: whole seasons, all hydrophones
- **realtime**: an hourly cron window that writes alerts

## Pipeline

```
per hydrophone h, per chunk c (default 60 min)
  fetch_hls[h,c] ──► hls_to_audio[h,c] ──┬──► detect_srkw[h,c] ──┐
  (anonymous S3,     (ffmpeg → 60 s      │   (raw per-window      │
   HLS .ts)           UTC-aligned FLAC)  │    P(call) + PNGs)     ├──► site_summary[h] ─┐
                                         └──► noise_psd[h,c] ─────┘   (clip calls +     │
                                              (orcasound_noise         noise join,      │
                                               PSD, ship/orca bands)   per-site thresh) │
                                                                                         ▼
                      aggregate_encounters (encounters, cross-site links,  ◄─────────────┘
                                            calls vs ship noise, alerts)
                                                       │
fetch_podcast[s] ──► detect_podcast[s] ──► score_validation ──► generate_report
(Pod.Cast labelled     (submission TSV)     (AU-PRC + threshold     (self-contained HTML)
 test sets)                                  sweep)
```

| Step | What it does |
|---|---|
| `fetch_hls` | Lists `s3://audio-orcasound-net/<hydrophone>/hls/<folder>/` anonymously, picks the folder(s) covering the chunk and downloads the ~10 s `.ts` segments in parallel. If the hydrophone is offline, the job writes an empty chunk and exits 0 (best-effort source). |
| `hls_to_audio` | Decodes each contiguous run with one ffmpeg call (no AAC clicks at segment boundaries), keeps the native sample rate, trims to the chunk and cuts epoch-aligned 60 s FLAC clips. |
| `detect_srkw` | OrcaHello v1 on CPU with 3 s windows and a 2 s hop. Saves the **raw** per-window probability, unthresholded, and renders spectrograms for clips that pass the default rule. |
| `noise_psd` | `orcasound_noise.pipeline.acoustic_util.wav_to_array`, the same call as ambient-sound-analysis's pipeline, applied to the clips already fetched: broadband, orca band (1–6 kHz), ship band (1–500 Hz) and third-octave PSD. |
| `site_summary` | Upstream `aggregate_predictions` (mean of the top 2 windows ≥ 0.6) turns windows into clip-level calls, joined with that minute's noise. Per-site threshold override via `--site-thresholds`. |
| `aggregate_encounters` | Merges positive clips into encounters (gap ≤ 10 min), links encounters across hydrophones that start within 6 h (candidate pod movement), computes detection rate by within-site ship-noise quintile, and writes `alerts.json` in realtime mode. Fails only if **every** hydrophone came back empty. |
| `fetch_podcast` → `detect_podcast` → `score_validation` | Downloads the labelled Pod.Cast test sets from `s3://acoustic-sandbox` (a required source, so it fails loudly), runs the detector and scores AU-PRC on 1 s windows using the `ModelEvaluation/score.py` method, plus a precision/recall/F1 threshold sweep. |
| `generate_report` | Builds one HTML file with KPIs, encounter swimlanes, tables, per-site timelines and validation curves. |

## Quick start

```bash
# 1. Build the container on an x86_64 Linux host (see ../APPTAINER.md)
apptainer build Apptainer/OrcaDetection_Container.sif Apptainer/OrcaDetection_Container.def

# 2. Known-answer smoke test (Bush Point positive + Point Robinson negative + Pod.Cast)
python3 workflow_generator.py --test
pegasus-plan --dir submit --submit -s compute -o local workflow.yml
```

### Default run (no arguments)

```bash
python3 workflow_generator.py
pegasus-plan --dir submit --submit -s compute -o local workflow.yml
```

With no `--start/--end`, the generator plans a demo backfill: Bush Point, Port
Townsend and Sunset Bay, 2024-11-02 12:00–20:00Z, with noise and Pod.Cast
validation (106 jobs; the same backfill without validation took 27 min on Studio). Results go to
`output/demo_20241102/`. That day has a confirmed SRKW pass, so the report has
real content:
- 4 encounters, 13:12–18:51Z
- cross-site links
- ship noise
- AU-PRC

The README's Validation section checks these encounters against listener
reports. A GUI launch with defaults (e.g. Pegasus AI Studio's Run form) gets
this run. The
default execution site is `compute`, as in Studio and the pegasus-gromacs
template; use `-e condorpool` on a plain HTCondor pool.

Outputs land in `output/<run_tag>/`, with the report at
`output/<run_tag>/report/orca_report.html`.

### Backfill

```bash
python3 workflow_generator.py --mode backfill \
    --start 2024-11-01T00:00Z --end 2024-11-08T00:00Z          # all 8 default hydrophones
python3 workflow_generator.py --mode backfill --start 2024-11-02T00:00Z --end 2024-11-03T00:00Z \
    --hydrophones rpi_orcasound_lab rpi_bush_point --skip-noise --validation off
```

### Near-real-time

```bash
python3 workflow_generator.py --mode realtime --lookback-min 60 --delay-min 15
# or schedule it: see realtime/run_realtime.sh and realtime/crontab.example
```

Realtime windows end on a multiple of `--lookback-min` (the top of the hour by
default), so hourly cron runs tile time with no gaps, even when cron is a few
minutes late. Validation is off by default in realtime mode.

### Validation only

```bash
python3 workflow_generator.py --validation-only                    # 2 small Pod.Cast sets (~230 MB)
python3 workflow_generator.py --validation-only --validation-full  # combined rounds 1-3 (~1.1 GB)
```

## Options

| Option | Default | Meaning |
|---|---|---|
| `--mode {backfill,realtime}` | backfill | time-window mode |
| `--start/--end` | | backfill range, ISO-8601 (no offset means UTC) |
| `--lookback-min / --delay-min` | 60 / 15 | realtime window length and lag behind now |
| `--hydrophones` | the 8 OrcaHello sites | from `config/hydrophones.json` |
| `--chunk-min` | 60 | audio per fetch→decode→detect chain |
| `--site-thresholds HYD=TH` | | per-site `pred_global_threshold` |
| `--encounter-gap-min` / `--link-window-h` | 10 / 6 | encounter merging and cross-site linking |
| `--skip-noise` | | drop the ship-noise branch |
| `--validation {auto,on,off}` / `--validation-full` / `--validation-only` | auto | Pod.Cast branch |
| `--max-fetch-jobs` | 16 | DAGMan cap on concurrent S3 fetch jobs |
| `--sif` | `Apptainer/OrcaDetection_Container.sif` | container image |
| `--allow-glideins` | off | let jobs match OSPool glideins (e.g. a Studio annex). Off by default: the glideins tested had no FUSE and run jobs nested in their own container, where Apptainer cannot unpack the image either |
| `--container-args` | `--unsquash` | extra `apptainer exec` flags; the default extracts the image so hosts without FUSE (OSPool glideins from a Studio annex) work, at ~15 s per job. Pass `''` to mount the SIF directly |

## Outputs (`output/<run_tag>/`)

| Path | Content |
|---|---|
| `detections/<site>_<chunk>_segments.csv` | raw per-window P(call): the reusable, threshold-free product |
| `spectrograms/<site>_<chunk>.tar` | PNGs of positive clips |
| `noise/<site>_<chunk>_{broadband,psd}.parquet` | ship/orca/broadband levels and third-octave PSD per minute |
| `sites/<site>_clips.csv`, `sites/<site>_timeline.png` | clip-level calls and noise per hydrophone |
| `summary/encounters.csv`, `cross_site_links.csv`, `noise_vs_detection.csv`, `encounters_timeline.png`, `alerts.json`, `summary.json` | cross-hydrophone results |
| `validation/metrics.tsv`, `threshold_sweep.csv`, `pr_curves.png` | AU-PRC per Pod.Cast dataset and OVERALL |
| `report/orca_report.html` | everything above in one file |

## Design notes

- **Data moved buckets.** Live HLS audio moved from `streaming-orcasound-net`
  (which now denies anonymous reads) to the Amazon-sponsored
  `audio-orcasound-net` in fall 2024. `--bucket` overrides it. Each hour of
  audio is about 40 MB of AAC per hydrophone.
- **Inference and thresholds are separate.** `detect_srkw` saves probabilities
  only. Recalibrating thresholds, which the model card recommends per
  deployment site, reruns `site_summary` and later steps, never inference.
- **No credentials.** Both buckets and the model are public. The weights are
  baked into the image at a pinned HF revision and read with
  `HF_HUB_OFFLINE=1`, so parallel jobs never hit the Hub.
- **Pinned upstream.** orcahello `b181da2`, ambient-sound-analysis `9b87ce9`,
  model revision `f870574`. `orcasound_noise` is installed `--no-deps` because
  its requirements pin a dashboard/GIS stack and a numpy that conflicts with
  torch.
- **Noise levels are uncalibrated** (dB re full scale). Noise-vs-detection
  bins are computed within each site, never across sites.
- **Cross-site links are candidates.** Two encounters within the link window
  may be the same pod moving or two different pods.
- **CPU throughput.** 30–50× real time on an M-series laptop (measured on the
  30 min test window, including spectrogram rendering), so a 60 min chunk takes
  roughly 1–2 min of detector time. Peak memory is about 1.8 GB, under the 4 GB
  requested.

## Validation

The workflow was checked in three independent ways (December 2026, on Pegasus AI
Studio). Each check covers a part the others cannot.

### 1. The scorer reproduces the published leaderboard

`score_validation` re-implements orcahello's `ModelEvaluation/score.py`. Fed
orcahello's own published submission files, it reproduces their published
AU-PRC table exactly (12/12 values to three decimals). Upstream `score.py`
(patched only for pandas 2) and ours also give identical results on our own
submissions.

### 2. Detector accuracy on Pod.Cast (`--validation-only --validation-full`)

| AU-PRC | Round 1 (OS_SVeirs 2019) | Round 2 (OrcasoundLab 2017) | Round 3 (Port Townsend 2019) | Overall |
|---|---|---|---|---|
| VGGish R1to12 (published) | 0.939 | 0.834 | 0.269 | 0.681 |
| FastAI-ResNet50 R1to7 (published) | 0.979 | 0.923 | 0.605 | 0.836 |
| FastAI-ResNet50 R1to12 (published) | 0.977 | 0.938 | 0.700 | 0.872 |
| **OrcaHello v1 in this workflow** | **0.956** | **0.921** | **0.670** | **0.849** |

Note the round mapping: Pod.Cast "round 1" is the 2019 OS_SVeirs set and
"round 2" is the 2017 OrcasoundLab set, despite the file names. The default
validation branch scores rounds 1 and 2 only.

### 3. Live path versus Orcasound listener reports (`tools/compare_reports.py`)

Pod.Cast never exercises the HLS fetch, the decode or the UTC timing. To check
them, a blind backfill over three hydrophones (2024-11-02 12:00–20:00Z, 1,440
clips, full audio coverage) was compared with the "whale" reports listeners
filed on live.orcasound.net:

| Hydrophone | Listener reports | Covered by an encounter | Encounters (UTC) | Corroborated |
|---|---|---|---|---|
| Bush Point | 30 (16:33–17:34) | 30 | 16:33–17:18, 17:34–17:38 | 2/2 |
| Sunset Bay | 29 (13:12–19:17) | 18 | 13:12–13:31, 18:40–18:51 | 2/2 |
| Port Townsend | 4 (17:37–18:22) | 0 | none | – |

- No uncorroborated encounters.
- Bush Point encounter edges match the listener report span to the minute.
- The missed reports are mostly ones listeners described as "faint", or as
  whistles and echolocation, which this call detector was not trained on.
  Clip confidence there was 0.37–0.57, under the 0.6 threshold.
- Two missed "reports" are chat messages, not call reports.
- Port Townsend is also the hardest Pod.Cast set (round 3).

Run the comparison on any backfill:

```bash
python3 tools/compare_reports.py --encounters output/<run_tag>/summary/encounters.csv \
    --clips output/<run_tag>/sites/rpi_bush_point_clips.csv --start <ISO> --end <ISO>
```

Listener reports are an imperfect reference. People report faint calls,
whistles and repeats, and nobody may be listening at other times. So treat
"covered" as a recall proxy and "corroborated" as a precision proxy.

## Local testing without Pegasus

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps "orcasound_noise @ git+https://github.com/orcasound/ambient-sound-analysis@9b87ce9889700f7bf525c2abbc0605913baeb406"
git clone https://github.com/orcasound/orcahello /tmp/orcahello && git -C /tmp/orcahello checkout b181da215a1afb33e630afb6d37135aa4e0d146c
huggingface-cli download orcasound/orcahello-srkw-detector-v1 --revision f8705749f36d65d870cc7b5d21e71802ae77059e --local-dir /tmp/orcahello-model
export ORCAHELLO_SRC=/tmp/orcahello/InferenceSystem/src ORCAHELLO_MODEL_DIR=/tmp/orcahello-model
./run_manual.sh          # all steps on the known-answer windows; ends with a PASS/FAIL check
pytest -q tests/         # offline unit tests (no network)
```

## Licence and attribution

Workflow code is under this repository's licence. The detector weights are
released under the **OrcaHello RAIL** licence. It prohibits use that violates
the Marine Mammal Protection Act or supports the captive-whale industry, and
it requires following Be Whale Wise guidelines. Cite the model as Mahajan,
Gogia and Agrawal, *orcahello-srkw-detector-v1*, Hugging Face,
doi:10.57967/hf/7703. Hydrophone audio comes from Orcasound's open-data
buckets, and the labelled test sets are from the Pod.Cast archive.
