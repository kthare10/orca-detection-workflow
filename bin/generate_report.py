#!/usr/bin/env python3
"""Build a self-contained HTML report (images inlined as base64).

Transformation name is generate_report, NOT report: Pegasus stages the
executable into the job's working directory under the transformation's name,
which would collide with the report/ output directory.
"""

import argparse
import base64
import html
import json
import logging
import os
import sys

import pandas as pd

sys.path.insert(0, os.getcwd())
import orca_common as oc  # noqa: E402

logger = logging.getLogger("generate_report")

CSS = """
body{font-family:system-ui,-apple-system,sans-serif;max-width:1100px;margin:2em auto;padding:0 16px;color:#222}
h1{margin-bottom:.2em}h2{border-bottom:1px solid #ddd;padding-bottom:.2em;margin-top:2em}
table{border-collapse:collapse;font-size:13px;margin:.5em 0}td,th{border:1px solid #ddd;padding:3px 8px;text-align:right}
th{background:#f4f4f4}td:first-child,th:first-child{text-align:left}img{max-width:100%}
.kpi{display:inline-block;margin:0 1.5em 1em 0}.kpi b{font-size:1.6em;display:block}.note{color:#666;font-size:13px}
"""


def img(path):
    if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
        return ""
    with open(path, "rb") as fh:
        return f'<img src="data:image/png;base64,{base64.b64encode(fh.read()).decode()}">'


def table(path, sep=",", limit=200):
    if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
        return "<p class=note>none</p>"
    df = pd.read_csv(path, sep=sep)
    df = df[[c for c in df.columns if not c.endswith("_epoch")]]
    if df.empty:
        return "<p class=note>none</p>"
    more = f"<p class=note>showing {limit} of {len(df)} rows</p>" if len(df) > limit else ""
    return df.head(limit).to_html(index=False, na_rep="", border=0) + more


def main():
    oc.setup_logging()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--title", default=None)
    p.add_argument("--run-tag", default=None,
                   help="used to build the title (Pegasus job arguments cannot contain spaces)")
    p.add_argument("--summary")
    p.add_argument("--encounters")
    p.add_argument("--links")
    p.add_argument("--noise-effect")
    p.add_argument("--swimlanes")
    p.add_argument("--timeline", action="append", default=[])
    p.add_argument("--val-metrics")
    p.add_argument("--val-sweep")
    p.add_argument("--val-pr")
    p.add_argument("--output", required=True)
    a = p.parse_args()

    if a.title is None:
        a.title = ("Orcasound SRKW detection: " + a.run_tag) if a.run_tag \
            else "Orcasound SRKW detection report"
    parts = [f"<h1>{html.escape(a.title)}</h1>"]
    if a.summary and os.path.exists(a.summary):
        with open(a.summary) as fh:
            s = json.load(fh)
        tr = s.get("time_range_utc") or ["", ""]
        parts.append(f"<p class=note>mode: {s['mode']} &middot; {tr[0]} &rarr; {tr[1]}</p>")
        for k, label in [("n_sites_with_audio", "sites with audio"), ("n_clips", "minutes of audio"),
                         ("n_positive_clips", "positive minutes"), ("n_encounters", "encounters"),
                         ("n_cross_site_links", "cross-site links"), ("n_alerts", "alerts")]:
            parts.append(f"<span class=kpi><b>{s.get(k, 0)}</b>{label}</span>")
        parts.append("<h2>Encounters</h2>" + img(a.swimlanes) + table(a.encounters))
        parts.append("<h2>Cross-hydrophone links</h2><p class=note>Encounter pairs at different "
                     "sites within the link window; candidate pod movement, not confirmed tracks."
                     "</p>" + table(a.links))
        parts.append("<h2>Calls vs. ship noise</h2><p class=note>Within-site ship-band (1&ndash;500 Hz)"
                     " quintiles; levels are uncalibrated dB re full scale, so compare within a "
                     "site only.</p>" + table(a.noise_effect))
        parts.append("<h2>Per-hydrophone timelines</h2>" + "".join(img(t) for t in a.timeline))
    if a.val_metrics:
        parts.append("<h2>Validation: Pod.Cast test sets</h2>" + table(a.val_metrics, sep="\t")
                     + img(a.val_pr) + "<h3>Threshold sweep (1 s windows)</h3>" + table(a.val_sweep))
    parts.append("<p class=note>Detector: OrcaHello SRKW detector v1 (orcasound/"
                 "orcahello-srkw-detector-v1, OrcaHello RAIL licence). Audio: Orcasound "
                 "hydrophone network, s3://audio-orcasound-net.</p>")

    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    with open(a.output, "w") as fh:
        fh.write(f"<!doctype html><html><head><meta charset=utf-8><title>{html.escape(a.title)}"
                 f"</title><style>{CSS}</style></head><body>{''.join(parts)}</body></html>")
    logger.info(f"Wrote {a.output}")


if __name__ == "__main__":
    main()
