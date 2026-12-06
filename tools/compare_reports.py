#!/usr/bin/env python3
"""Compare a run's encounters with Orcasound listener reports (external ground truth).

The Pod.Cast validation branch scores the detector on labelled WAV files. It
never exercises the live path (HLS fetch, decode, UTC timing). This tool
checks that path against an independent source: the reports that people
listening on live.orcasound.net file, tagged "whale" (also "vessel"/"other",
plus "machine" reports from OrcaHello).

For each hydrophone in the run it reports:
  - reports covered: whale reports that fall inside an encounter, or within
    --tolerance-min of one (a recall proxy; listeners also report calls
    that are too faint for the detector, and repeat reports of one call)
  - encounters corroborated: encounters with at least one whale report
    within --tolerance-min (a precision proxy; no report does not prove a
    false positive, since nobody may have been listening)

Run it on the workflow outputs after a backfill run, for example:

  python3 tools/compare_reports.py --encounters output/<run_tag>/summary/encounters.csv \\
      --clips output/<run_tag>/sites/rpi_bush_point_clips.csv \\
      --start 2024-11-02T12:00Z --end 2024-11-02T20:00Z
"""

import argparse
import json
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import pandas as pd

API = "https://live.orcasound.net/api/json"
UA = {"User-Agent": "orca-detection-workflow/compare_reports"}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def iso(ts):
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_reports(start, end):
    feeds = {f["id"]: f["attributes"].get("node_name") for f in get(f"{API}/feeds")["data"]}
    rows, offset = [], 0
    while True:
        q = urllib.parse.urlencode({"filter[timestamp][gte]": start, "filter[timestamp][lte]": end,
                                    "page[limit]": 200, "page[offset]": offset, "sort": "timestamp"})
        page = get(f"{API}/detections?{q}").get("data", [])
        for r in page:
            a = r["attributes"]
            rows.append({"hydrophone": feeds.get(a["feed_id"], a["feed_id"]), "source": a["source"],
                         "category": a["category"],
                         "epoch": pd.Timestamp(a["timestamp"]).timestamp()})
        if len(page) < 200:
            break
        offset += 200
    return pd.DataFrame(rows, columns=["hydrophone", "source", "category", "epoch"])


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--encounters", required=True, help="summary/encounters.csv from the run")
    p.add_argument("--clips", action="append", default=[],
                   help="sites/<hyd>_clips.csv; gives the hydrophones and time span that had audio")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--tolerance-min", type=float, default=10.0)
    p.add_argument("--output", help="optional CSV with one row per hydrophone")
    a = p.parse_args()

    start, end = iso(a.start), iso(a.end)
    tol = a.tolerance_min * 60
    enc = pd.read_csv(a.encounters) if a.encounters else pd.DataFrame()
    rep = fetch_reports(start, end)
    whale = rep[rep.category == "whale"]

    sites = set(enc.hydrophone) if len(enc) else set()
    covered_span = {}
    for f in a.clips:
        c = pd.read_csv(f)
        if len(c):
            h = c.hydrophone.iloc[0]
            sites.add(h)
            covered_span[h] = (c.clip_start_epoch.min(), c.clip_start_epoch.max() + 60)

    out = []
    for h in sorted(sites):
        e = enc[enc.hydrophone == h] if len(enc) else enc
        w = whale[(whale.hydrophone == h) & (whale.source == "human")]
        if h in covered_span:  # only count reports while the hydrophone had audio
            lo, hi = covered_span[h]
            w = w[(w.epoch >= lo) & (w.epoch <= hi)]
        hit = [((e.start_epoch - tol <= t) & (t <= e.end_epoch + 60 + tol)).any() for t in w.epoch]
        corro = [((w.epoch >= s - tol) & (w.epoch <= x + 60 + tol)).any()
                 for s, x in zip(e.start_epoch, e.end_epoch)]
        fmt = lambda t: datetime.fromtimestamp(t, timezone.utc).strftime("%H:%M")  # noqa: E731
        row = {
            "hydrophone": h,
            "human_whale_reports": len(w),
            "reports_covered": int(sum(hit)),
            "report_span_utc": f"{fmt(w.epoch.min())}-{fmt(w.epoch.max())}" if len(w) else "",
            "encounters": len(e),
            "encounters_corroborated": int(sum(corro)),
            "encounter_spans_utc": "; ".join(f"{fmt(s)}-{fmt(x + 60)}"
                                            for s, x in zip(e.start_epoch, e.end_epoch)),
            "machine_reports": int(((rep.hydrophone == h) & (rep.source == "machine")).sum()),
        }
        out.append(row)

    df = pd.DataFrame(out)
    pd.set_option("display.width", 200, "display.max_colwidth", 80)
    print(df.to_string(index=False))
    if a.output:
        df.to_csv(a.output, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
