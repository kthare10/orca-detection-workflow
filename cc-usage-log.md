# Claude Code Usage Log

## Session: 2026-12-05 20:02

- **Project**: orca-detection-workflow (~/pegasus/workflows/orca-detection-workflow)
- **Task summary**: Designed and built a Pegasus workflow for SRKW call detection across the Orcasound hydrophone network. It covers backfill and hourly realtime modes, a ship-noise branch and Pod.Cast validation, and was verified end to end on real data without Pegasus.
- **Workflow stage**: design, coding, testing, documentation
- **Prompts**: 5
  1. Design an orca-detection workflow from orcasound/orca-action-workflow and orcasound/orcahello
  2. Start fresh in this directory: both modes, ship-noise branch in v1, validation included
  3. What is the state of this workflow
  4. Log session (in ~/pegasus/cc-usage-log.md)
  5. Add the session log inside the workflow directory
- **Tool calls**: exact count unavailable (session spans a context compaction)
- **Agent tasks**: 0
- **Models used**: Opus 5.5
- **Estimated cost (USD)**: unavailable
- **Input tokens**: unavailable
- **Output tokens**: unavailable
- **Files created**:
  - `workflow_generator.py`, `run_manual.sh`, `README.md`, `requirements.txt`, `.gitignore`, `cc-usage-log.md`
  - `bin/`: orca_common, fetch_hls, hls_to_audio, detect_srkw, noise_psd, site_summary, aggregate_encounters, fetch_podcast, detect_podcast, score_validation, generate_report (.py)
  - `config/hydrophones.json`, `config/model_config.yaml`
  - `Apptainer/OrcaDetection_Container.def`
  - `realtime/run_realtime.sh`, `realtime/crontab.example`
  - `tests/test_workflow.py`
- **Files modified**: ~/pegasus/CLAUDE.md (workflow list entry), ~/pegasus/cc-usage-log.md, memory index plus memory `orcasound-bucket-moved.md`
- **Key decisions / milestones**:
  - **Data:** live HLS audio moved from `streaming-orcasound-net` (now 403 for anonymous reads) to `audio-orcasound-net`, which is the default `--bucket`.
  - **Pinned upstream:** orcahello `b181da2`, HF model revision `f870574` (weights baked into the image, `HF_HUB_OFFLINE=1`), ambient-sound-analysis `9b87ce9` (`orcasound_noise` installed `--no-deps` because of numpy/taipy/geopandas pin conflicts).
  - **Design:**
    - `detect_srkw` stores raw per-window scores, so changing thresholds reruns only the summary jobs, not inference.
    - Fetch is best-effort (an empty chunk exits 0); Pod.Cast downloads are required and fail loudly.
    - `aggregate_encounters` fails only if every hydrophone is empty.
  - **Scoring:** Pod.Cast AU-PRC re-implemented because upstream `score.py` uses the removed pandas `.append`.
  - **Bugs fixed:** sequential segment downloads (now a thread pool); duplicate noise rows from millisecond clip offsets; realtime windows that gapped or overlapped under cron jitter (now aligned to multiples of the lookback; cron at :20).
  - **Results (`run_manual.sh`, real data):**
    - Bush Point positive window: 20/30 clips flagged, one encounter 16:41–17:09Z, peak 0.97
    - Point Robinson negative: 0/30 clips flagged
    - Pod.Cast OrcasoundLab 2017: AU-PRC 0.921, best F1 0.875 at 0.55
    - Known-answer check: PASS
    - Unit tests: 10/10 pass
  - **DAG sizes:** `--test` 17 jobs, realtime 42, one-day 8-site backfill 783.
  - **Open:**
    - Build the `.sif` on an x86_64 host (e.g. pegasus2), then make the first Pegasus submission.
    - `git init`.
    - The README throughput figure (17×) disagrees with the latest measurement (30–50×).
    - Point Robinson's ship-band noise is nearly constant (likely self-noise).
