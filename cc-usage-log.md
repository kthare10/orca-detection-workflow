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

## Session: 2026-12-05 20:04 (continued: repo + Studio test)

- **Project**: orca-detection-workflow
- **Task summary**: Created the GitHub repo, built the Apptainer image on Pegasus AI Studio, and ran the `--test` workflow there until it passed end to end (run0004, 40/40 jobs, 15 min 9 s). Fixed four issues that only show up under Pegasus/Studio.
- **Workflow stage**: deployment, debugging, testing
- **Prompts**: 8 (create repo under kthare10 and test in Studio; repo created by user; Studio is running; use the studio.pegasus-ai.org pod; I don't need to run Studio locally; I restarted my container, restart the workflow; add default values so the generator doesn't fail; update)
- **Tool calls**: ~75 (approximate); **Agent tasks**: 0; **Models used**: Opus 5.5
- **Estimated cost / tokens**: unavailable
- **Files modified**: workflow_generator.py, bin/detect_srkw.py, bin/generate_report.py, README.md, realtime/run_realtime.sh, tests/test_workflow.py, .gitignore
- **Key decisions / milestones**:
  - **Repo:** https://github.com/kthare10/orca-detection-workflow (user created it with LICENSE and a GitHub .gitignore). Rebased onto it, merged the .gitignore files. Signed commits e3014e9, 9e9e4ce, 75f9591, 970344a, 9f772a5.
  - **Studio:** pod jupyter-kthare10, `~/workflows/orca-detection-workflow`. SIF built there (928 MB, smoke check ok). Site `compute`.
  - **Fix: defaults.** No-arg generator falls back to the `--test` windows; default site is `compute`.
  - **Fix: FUSE.** Annex OSPool glideins have no FUSE, so the container now runs with `--unsquash` (`--container-args`).
  - **Fix: memory.** detect_srkw spectrograms (pcolormesh, full band) peaked at 6.2 GB and broke the 4 GB limit; now imshow on 0–12 kHz, 1.8 GB, scores unchanged.
  - **Fix: report title.** generate_report's title with spaces was split by Pegasus; it now takes `--run-tag`. Added a test that no job argument contains whitespace (15 tests pass).
  - **Results on Studio:** Bush Point encounter 16:41–17:09Z (20 clips, peak 0.97); Point Robinson 0 clips; Pod.Cast AU-PRC OrcasoundLab 0.921, OS_SVeirs 0.956, overall 0.938.

## Session: 2026-12-05 22:57 (continued: validation + useful defaults)

- **Project**: orca-detection-workflow
- **Task summary**: Validated the workflow three independent ways on Pegasus AI Studio and made the no-argument default a validated, scientifically useful demo backfill.
- **Workflow stage**: validation, debugging, documentation
- **Prompts**: 6 (how to validate it's doing the right thing; yes please; status; run finished; make default parameters give useful results / log; log)
- **Tool calls**: ~60 (approximate); **Agent tasks**: 0; **Models used**: Opus 5.5
- **Estimated cost / tokens**: unavailable
- **Files created**: tools/compare_reports.py
- **Files modified**: workflow_generator.py, README.md, tests/test_workflow.py
- **Key decisions / milestones**:
  - **Scorer check:** orcahello's published submission files scored with our score_validation reproduce their leaderboard 12/12 to three decimals. Upstream score.py (pandas-2 patch only) gives identical results to ours.
  - **Round mapping:** Pod.Cast round 1 = OS_SVeirs 2019 and round 2 = OrcasoundLab 2017 (the file names are misleading).
  - **Full Pod.Cast (run0005):** v1 AU-PRC 0.956 / 0.921 / 0.670, overall 0.849. Published FastAI-ResNet50 R1to7 0.836, R1to12 0.872.
  - **Listener-report cross-check (run0007):** 3 sites, 2024-11-02 12:00–20:00Z, 1,440 clips, 27 min. All 4 encounters corroborated by live.orcasound.net listener reports. Bush Point 30/30 reports covered, Sunset Bay 18/29, Port Townsend 0/4. The misses were mostly "faint" reports or whistles/echolocation (confidence 0.37–0.57).
  - **New tool:** tools/compare_reports.py fetches Orcasound reports (public JSON API) and scores encounters against them.
  - **Fix: glideins.** --unsquash does not rescue annex glideins (nested container, missing TMPDIR), so jobs now default to GLIDEIN_Site undefined (--allow-glideins opts in). Patched run0005's held score job in place with condor_qedit.
  - **Default run:** no arguments now means the validated demo backfill (3 sites, 8 h, noise and validation on, run tag demo_20241102, 106 jobs). --test stays the 30-min smoke test.
  - **Commits:** 56c348d, 0dcee43, 3c3920a (signed, pushed). The Studio checkout is synced.
