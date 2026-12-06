#!/usr/bin/env python3
"""Merge clip-level calls into encounters, link them across hydrophones, and
relate detections to ship noise.

1. Encounters: positive clips at one hydrophone are merged when they are at
   most --gap-min apart. Each encounter keeps its start, end, number of
   positive clips, peak/mean confidence and median noise.
2. Cross-site links: pairs of encounters at different hydrophones that start
   within --link-window-h of each other. The lag (b minus a) is a candidate
   for the direction the pod travelled between sites. These are candidates
   only: a link can also be two different pods.
3. Calls vs. ship noise: within each site, clips are binned into ship-band
   (1-500 Hz) noise quintiles. Bins are per site because the levels are
   uncalibrated dBFS. For each bin we report the positive-clip rate. A rate
   that falls as noise rises fits acoustic masking. It is not proof: whales
   and ships may simply avoid each other.
4. alerts.json (realtime mode): encounters still active after --alert-since.

Exits non-zero only when EVERY hydrophone produced no audio, so one offline
site never fails the run.
"""

import argparse
import json
import logging
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
import orca_common as oc  # noqa: E402

logger = logging.getLogger("aggregate_encounters")

ENC_FIELDS = ["encounter_id", "hydrophone", "start_utc", "end_utc", "start_epoch", "end_epoch",
              "duration_min", "n_pos_clips", "peak_confidence", "mean_confidence",
              "median_ship_bb", "median_comm_bb", "site_median_ship_bb"]
LINK_FIELDS = ["encounter_a", "hydrophone_a", "start_a_utc", "encounter_b", "hydrophone_b",
               "start_b_utc", "lag_min"]
NOISE_FIELDS = ["hydrophone", "ship_bb_quintile", "ship_bb_lo", "ship_bb_hi", "n_clips",
                "n_pos", "detection_rate", "median_comm_bb"]


def find_encounters(clips, gap_s, clip_s):
    encs = []
    for hyd, g in clips.groupby("hydrophone"):
        site_ship = g["ship_bb"].median() if g["ship_bb"].notna().any() else np.nan
        pos = g[g["global_prediction"] == 1].sort_values("clip_start_epoch")
        if pos.empty:
            continue
        group, last = [], None
        for _, r in pos.iterrows():
            if last is not None and r["clip_start_epoch"] - last > gap_s + clip_s:
                encs.append((hyd, pd.DataFrame(group), site_ship))
                group = []
            group.append(r)
            last = r["clip_start_epoch"]
        encs.append((hyd, pd.DataFrame(group), site_ship))

    rows = []
    for i, (hyd, e, site_ship) in enumerate(sorted(encs, key=lambda x: x[1]["clip_start_epoch"].min())):
        s, t = float(e["clip_start_epoch"].min()), float(e["clip_start_epoch"].max()) + clip_s
        rows.append({
            "encounter_id": f"E{i + 1:04d}", "hydrophone": hyd,
            "start_utc": oc.utc_iso(s), "end_utc": oc.utc_iso(t),
            "start_epoch": s, "end_epoch": t, "duration_min": round((t - s) / 60, 1),
            "n_pos_clips": len(e), "peak_confidence": round(e["global_confidence"].max(), 3),
            "mean_confidence": round(e["global_confidence"].mean(), 3),
            "median_ship_bb": _r(e["ship_bb"].median()), "median_comm_bb": _r(e["comm_bb"].median()),
            "site_median_ship_bb": _r(site_ship),
        })
    return pd.DataFrame(rows, columns=ENC_FIELDS)


def _r(x):
    return None if x is None or pd.isna(x) else round(float(x), 2)


def link_encounters(enc, window_s):
    rows = []
    recs = enc.sort_values("start_epoch").to_dict("records")
    for i, a in enumerate(recs):
        for b in recs[i + 1:]:
            lag = b["start_epoch"] - a["start_epoch"]
            if lag > window_s:
                break
            if b["hydrophone"] != a["hydrophone"]:
                rows.append({"encounter_a": a["encounter_id"], "hydrophone_a": a["hydrophone"],
                             "start_a_utc": a["start_utc"], "encounter_b": b["encounter_id"],
                             "hydrophone_b": b["hydrophone"], "start_b_utc": b["start_utc"],
                             "lag_min": round(lag / 60, 1)})
    return pd.DataFrame(rows, columns=LINK_FIELDS)


def noise_effect(clips):
    rows = []
    for hyd, g in clips.groupby("hydrophone"):
        g = g.dropna(subset=["ship_bb"])
        if len(g) < 10 or g["ship_bb"].nunique() < 5:
            continue
        g = g.assign(q=pd.qcut(g["ship_bb"], 5, labels=False, duplicates="drop"))
        for q, b in g.groupby("q"):
            rows.append({"hydrophone": hyd, "ship_bb_quintile": int(q) + 1,
                         "ship_bb_lo": _r(b["ship_bb"].min()), "ship_bb_hi": _r(b["ship_bb"].max()),
                         "n_clips": len(b), "n_pos": int(b["global_prediction"].sum()),
                         "detection_rate": round(b["global_prediction"].mean(), 4),
                         "median_comm_bb": _r(b["comm_bb"].median())})
    return pd.DataFrame(rows, columns=NOISE_FIELDS)


def plot_swimlanes(clips, enc, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sites = sorted(clips["hydrophone"].unique()) if len(clips) else []
    fig, ax = plt.subplots(figsize=(12, 0.6 * max(len(sites), 1) + 1.5))
    for i, h in enumerate(sites):
        g = clips[clips["hydrophone"] == h]
        t = pd.to_datetime(g["clip_start_epoch"], unit="s")
        ax.plot(t, np.full(len(g), i), "|", c="0.8", ms=6)  # audio coverage
        for _, e in enc[enc["hydrophone"] == h].iterrows():
            ax.plot(pd.to_datetime([e["start_epoch"], e["end_epoch"]], unit="s"), [i, i],
                    c="tab:red", lw=6, solid_capstyle="butt")
    ax.set_yticks(range(len(sites)))
    ax.set_yticklabels([s.replace("rpi_", "") for s in sites])
    ax.set_title("Audio coverage (grey) and SRKW encounters (red)")
    ax.set_xlabel("UTC")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    oc.setup_logging()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--clips", action="append", required=True)
    p.add_argument("--clip-s", type=int, default=60)
    p.add_argument("--gap-min", type=float, default=10.0)
    p.add_argument("--link-window-h", type=float, default=6.0)
    p.add_argument("--mode", choices=["backfill", "realtime"], default="backfill")
    p.add_argument("--alert-since", type=float, default=None)
    p.add_argument("--encounters", required=True)
    p.add_argument("--links", required=True)
    p.add_argument("--noise-effect", required=True)
    p.add_argument("--swimlanes", required=True)
    p.add_argument("--alerts", required=True)
    p.add_argument("--summary", required=True)
    a = p.parse_args()

    frames = [pd.read_csv(c) for c in a.clips]
    clips = pd.concat([f for f in frames if len(f)]) if any(len(f) for f in frames) else frames[0]
    for col in ("ship_bb", "comm_bb", "bb"):
        clips[col] = pd.to_numeric(clips[col], errors="coerce")

    enc = find_encounters(clips, a.gap_min * 60, a.clip_s) if len(clips) else pd.DataFrame(columns=ENC_FIELDS)
    links = link_encounters(enc, a.link_window_h * 3600) if len(enc) else pd.DataFrame(columns=LINK_FIELDS)
    noise = noise_effect(clips) if len(clips) else pd.DataFrame(columns=NOISE_FIELDS)

    for path in (a.encounters, a.links, a.noise_effect, a.swimlanes, a.alerts, a.summary):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    enc.to_csv(a.encounters, index=False)
    links.to_csv(a.links, index=False)
    noise.to_csv(a.noise_effect, index=False)
    plot_swimlanes(clips, enc, a.swimlanes)

    since = a.alert_since if a.alert_since is not None else -np.inf
    active = enc[enc["end_epoch"] >= since] if a.mode == "realtime" else enc.iloc[0:0]
    with open(a.alerts, "w") as fh:
        json.dump({"mode": a.mode, "since_utc": oc.utc_iso(since) if np.isfinite(since) else None,
                   "alerts": active.drop(columns=["start_epoch", "end_epoch"]).to_dict("records")},
                  fh, indent=2, default=str)

    per_site = {}
    for h, g in clips.groupby("hydrophone"):
        per_site[h] = {"clips": int(len(g)), "audio_min": int(len(g)) * a.clip_s / 60,
                       "positive_clips": int(g["global_prediction"].sum()),
                       "encounters": int((enc["hydrophone"] == h).sum())}
    summary = {"mode": a.mode, "n_sites_with_audio": len(per_site), "n_clips": int(len(clips)),
               "n_positive_clips": int(clips["global_prediction"].sum()) if len(clips) else 0,
               "n_encounters": int(len(enc)), "n_cross_site_links": int(len(links)),
               "n_alerts": int(len(active)), "sites": per_site,
               "time_range_utc": [oc.utc_iso(clips["clip_start_epoch"].min()),
                                  oc.utc_iso(clips["clip_start_epoch"].max() + a.clip_s)]
               if len(clips) else None}
    with open(a.summary, "w") as fh:
        json.dump(summary, fh, indent=2)
    logger.info(json.dumps(summary, indent=2))

    if not len(clips):
        logger.error("Every hydrophone came back empty: no audio in this run at all.")
        sys.exit(1)


if __name__ == "__main__":
    main()
