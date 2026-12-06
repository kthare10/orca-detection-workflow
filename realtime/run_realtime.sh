#!/bin/bash
# run_realtime.sh: generate and submit one near-real-time detection run.
#
# Each invocation covers the most recent LOOKBACK_MIN minutes, ending DELAY_MIN
# ago (HLS segments reach S3 with some lag). Runs are independent, each with
# its own output/realtime_<start>_<end>/ directory, so cron can fire this every
# LOOKBACK_MIN minutes. See crontab.example.
#
# Alerts for an encounter still active in the window land in
#   output/<run_tag>/summary/alerts.json
# Hook a notifier onto that file (cron, a Pegasus notification, or a watcher).
set -euo pipefail
WF="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WF"

LOOKBACK_MIN="${LOOKBACK_MIN:-60}"
DELAY_MIN="${DELAY_MIN:-15}"
SITE="${SITE:-condorpool}"
EXTRA_ARGS="${EXTRA_ARGS:-}"       # e.g. "--hydrophones rpi_orcasound_lab rpi_bush_point"

[ -f .venv/bin/activate ] && source .venv/bin/activate
mkdir -p realtime/dags realtime/logs runs
STAMP="$(date -u +%Y%m%dT%H%MZ)"
DAG="realtime/dags/workflow-rt-$STAMP.yml"

# shellcheck disable=SC2086
python3 workflow_generator.py --mode realtime --lookback-min "$LOOKBACK_MIN" \
    --delay-min "$DELAY_MIN" --chunk-min "$LOOKBACK_MIN" -e "$SITE" -o "$DAG" $EXTRA_ARGS \
    >> "realtime/logs/$STAMP.log" 2>&1

pegasus-plan --submit -s "$SITE" -o local --dir runs "$DAG" >> "realtime/logs/$STAMP.log" 2>&1
echo "submitted $DAG (log realtime/logs/$STAMP.log)"
