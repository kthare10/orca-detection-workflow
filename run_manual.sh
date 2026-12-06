#!/bin/bash
# run_manual.sh: run every wrapper in DAG order, without Pegasus, on the --test
# known-answer windows (Bush Point positive, Point Robinson negative) plus the
# small Pod.Cast validation set. Catches tool, argument and data problems in
# minutes instead of a plan/submit cycle.
#
# Inside the container:  apptainer exec Apptainer/OrcaDetection_Container.sif ./run_manual.sh
# On a dev box: source .venv/bin/activate, then set ORCAHELLO_SRC (orcahello
# InferenceSystem/src at the pinned commit) and ORCAHELLO_MODEL_DIR (directory
# with model.safetensors) before running ./run_manual.sh.
#
#   SKIP_VALIDATION=1 ./run_manual.sh     # detection branch only
#   WORK=/some/dir ./run_manual.sh        # choose the work directory
set -euo pipefail

WF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK:-$WF/manual_test}"
BIN="$WF/bin"
mkdir -p "$WORK"
cd "$WORK"
# Pegasus stages these support files into each job's CWD; mimic that.
cp "$BIN/orca_common.py" "$WF/config/model_config.yaml" .

step() { echo; echo "=== $* ==="; }
check() { [ -s "$1" ] || { echo "MISSING/EMPTY: $1"; exit 1; }; echo "  ok: $1"; }

# hydrophone short_id start end  (start/end in Unix seconds, UTC)
CHUNKS=(
  "rpi_bush_point bush_point_20241102T1640Z 1730565600 1730567400"
  "rpi_point_robinson point_robinson_20251101T2215Z 1762035300 1762037100"
)

for c in "${CHUNKS[@]}"; do
  read -r HYD CID T0 T1 <<<"$c"
  step "fetch_hls $CID"
  python3 "$BIN/fetch_hls.py" --hydrophone "$HYD" --start "$T0" --end "$T1" --output "fetch/$CID.tar"
  check "fetch/$CID.tar"
  step "hls_to_audio $CID"
  python3 "$BIN/hls_to_audio.py" --input "fetch/$CID.tar" --start "$T0" --end "$T1" --output "audio/$CID.tar"
  check "audio/$CID.tar"
  step "detect_srkw $CID"
  python3 "$BIN/detect_srkw.py" --input "audio/$CID.tar" --model-config model_config.yaml \
    --segments "detections/${CID}_segments.csv" --spectrograms "spectrograms/$CID.tar"
  check "detections/${CID}_segments.csv"
  step "noise_psd $CID"
  python3 "$BIN/noise_psd.py" --input "audio/$CID.tar" \
    --broadband "noise/${CID}_broadband.parquet" --psd "noise/${CID}_psd.parquet"
  check "noise/${CID}_broadband.parquet"
  step "site_summary $HYD"
  python3 "$BIN/site_summary.py" --hydrophone "$HYD" --model-config model_config.yaml \
    --segments "detections/${CID}_segments.csv" --broadband "noise/${CID}_broadband.parquet" \
    --clips "sites/${HYD}_clips.csv" --timeline "sites/${HYD}_timeline.png"
  check "sites/${HYD}_clips.csv"
done

step "aggregate_encounters"
python3 "$BIN/aggregate_encounters.py" --mode backfill \
  --clips sites/rpi_bush_point_clips.csv --clips sites/rpi_point_robinson_clips.csv \
  --encounters summary/encounters.csv --links summary/cross_site_links.csv \
  --noise-effect summary/noise_vs_detection.csv --swimlanes summary/encounters_timeline.png \
  --alerts summary/alerts.json --summary summary/summary.json
check summary/summary.json

VAL_ARGS=()
if [ -z "${SKIP_VALIDATION:-}" ]; then
  SET=OrcasoundLab09272017_Test
  step "fetch_podcast $SET"
  [ -s "validation/$SET.tar.gz" ] || python3 "$BIN/fetch_podcast.py" \
    --key "labeled-data/detection/test/$SET.tar.gz" --output "validation/$SET.tar.gz"
  check "validation/$SET.tar.gz"
  step "detect_podcast $SET"
  python3 "$BIN/detect_podcast.py" --input "validation/$SET.tar.gz" --dataset "$SET" \
    --model-config model_config.yaml --submission "validation/${SET}_submission.tsv" \
    --labels "validation/${SET}_labels.tsv" --durations "validation/${SET}_durations.tsv"
  check "validation/${SET}_submission.tsv"
  step "score_validation"
  python3 "$BIN/score_validation.py" --submission "validation/${SET}_submission.tsv" \
    --labels "validation/${SET}_labels.tsv" --durations "validation/${SET}_durations.tsv" \
    --metrics validation/metrics.tsv --sweep validation/threshold_sweep.csv \
    --pr-plot validation/pr_curves.png
  check validation/metrics.tsv
  VAL_ARGS=(--val-metrics validation/metrics.tsv --val-sweep validation/threshold_sweep.csv
            --val-pr validation/pr_curves.png)
fi

step "generate_report"
python3 "$BIN/generate_report.py" --title "Orcasound SRKW detection: manual test" \
  --summary summary/summary.json --encounters summary/encounters.csv \
  --links summary/cross_site_links.csv --noise-effect summary/noise_vs_detection.csv \
  --swimlanes summary/encounters_timeline.png \
  --timeline sites/rpi_bush_point_timeline.png --timeline sites/rpi_point_robinson_timeline.png \
  ${VAL_ARGS[@]+"${VAL_ARGS[@]}"} --output report/orca_report.html
check report/orca_report.html

step "Expected: Bush Point positive clips > 0, Point Robinson positive clips == 0"
python3 - <<'EOF'
import json
s = json.load(open("summary/summary.json"))["sites"]
bp = s.get("rpi_bush_point", {}).get("positive_clips", 0)
pr = s.get("rpi_point_robinson", {}).get("positive_clips", 0)
print(f"  Bush Point positive clips:     {bp}")
print(f"  Point Robinson positive clips: {pr}")
ok = bp > 0 and pr == 0
print("  KNOWN-ANSWER CHECK:", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
EOF
echo; echo "Report: $WORK/report/orca_report.html"
