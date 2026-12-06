#!/usr/bin/env python3
"""Per-hydrophone summary: windows -> clip-level calls, joined with noise.

Applies the upstream OrcaHello aggregation (model.prediction.
aggregate_predictions) to the saved per-window confidences. That means a
per-site threshold override (the model card asks deployers to calibrate per
site) changes only this cheap job, not inference.

Outputs:
  clips CSV:    one row per clip with global_confidence/prediction and the
                broadband / orca-band / ship-band noise level for that minute
  timeline PNG: clip confidence over time with positives marked, plus the
                ship-band and orca-band noise underneath
"""

import argparse
import logging
import os
import sys

import pandas as pd

sys.path.insert(0, os.getcwd())
import orca_common as oc  # noqa: E402

logger = logging.getLogger("site_summary")

CLIP_FIELDS = ["hydrophone", "clip", "clip_start_utc", "clip_start_epoch", "n_windows",
               "n_pos_windows", "max_confidence", "global_confidence", "global_prediction",
               "bb", "comm_bb", "ship_bb"]


def load_noise(paths):
    frames = []
    for p in paths or []:
        try:
            df = pd.read_parquet(p)
        except Exception as e:
            logger.warning(f"unreadable noise file {p}: {e}")
            continue
        if len(df):
            frames.append(df[["bb", "comm_bb", "ship_bb"]])
    if not frames:
        return None
    noise = pd.concat(frames).sort_index()
    noise.index = pd.to_datetime(noise.index)
    return noise[~noise.index.duplicated(keep="first")]


def plot_timeline(clips, hyd, threshold, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    has_noise = clips["ship_bb"].notna().any() if len(clips) else False
    fig, axes = plt.subplots(2 if has_noise else 1, 1, figsize=(12, 5 if has_noise else 3),
                             sharex=True, squeeze=False)
    ax = axes[0][0]
    if len(clips):
        t = pd.to_datetime(clips["clip_start_epoch"], unit="s")
        pos = clips["global_prediction"] == 1
        ax.scatter(t[~pos], clips.loc[~pos, "global_confidence"], s=6, c="tab:gray", label="no call")
        ax.scatter(t[pos], clips.loc[pos, "global_confidence"], s=14, c="tab:red", label="SRKW call")
        ax.legend(loc="upper right", fontsize=8)
    else:
        ax.text(0.5, 0.5, "no audio", ha="center", va="center", transform=ax.transAxes)
    ax.axhline(threshold, ls="--", lw=0.8, c="k")
    ax.set_ylim(0, 1)
    ax.set_ylabel("clip confidence")
    ax.set_title(f"{hyd}: SRKW detections")
    if has_noise:
        ax2 = axes[1][0]
        ax2.plot(t, clips["ship_bb"], lw=0.8, label="ship band 1-500 Hz")
        ax2.plot(t, clips["comm_bb"], lw=0.8, label="orca band 1-6 kHz")
        ax2.set_ylabel("dB re FS")
        ax2.legend(loc="upper right", fontsize=8)
    axes[-1][0].set_xlabel("UTC")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    oc.setup_logging()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--hydrophone", required=True)
    p.add_argument("--segments", action="append", required=True)
    p.add_argument("--broadband", action="append", default=[])
    p.add_argument("--model-config", required=True)
    p.add_argument("--global-threshold", type=float, default=None,
                   help="override pred_global_threshold for this site")
    p.add_argument("--local-threshold", type=float, default=None,
                   help="override pred_local_threshold for this site")
    p.add_argument("--clips", required=True)
    p.add_argument("--timeline", required=True)
    a = p.parse_args()

    import yaml
    sys.path.insert(0, oc.ORCAHELLO_SRC)
    from model.types import GlobalPredictionConfig

    with open(a.model_config) as fh:
        gp_dict = yaml.safe_load(fh).get("global_prediction", {})
    if a.global_threshold is not None:
        gp_dict["pred_global_threshold"] = a.global_threshold
    if a.local_threshold is not None:
        gp_dict["pred_local_threshold"] = a.local_threshold
    gp = GlobalPredictionConfig(**gp_dict)
    logger.info(f"{a.hydrophone}: aggregation {gp}")

    frames = [pd.read_csv(s) for s in a.segments if os.path.getsize(s) > 0]
    seg = pd.concat(frames) if frames else pd.DataFrame()
    noise = load_noise(a.broadband)

    rows = []
    if len(seg):
        for clip, g in seg.groupby("clip", sort=False):
            recs = g.to_dict("records")
            local, gpred, gconf = oc.aggregate(recs, gp)
            start = float(g["clip_start_epoch"].iloc[0])
            row = {"hydrophone": a.hydrophone, "clip": clip,
                   "clip_start_utc": oc.utc_iso(start), "clip_start_epoch": start,
                   "n_windows": len(recs), "n_pos_windows": int(sum(local)),
                   "max_confidence": round(float(g["confidence"].max()), 5),
                   "global_confidence": round(float(gconf), 5),
                   "global_prediction": int(gpred), "bb": None, "comm_bb": None, "ship_bb": None}
            if noise is not None:
                minute = pd.Timestamp(int(round(start)) // 60 * 60, unit="s")
                if minute in noise.index:
                    for k in ("bb", "comm_bb", "ship_bb"):
                        row[k] = round(float(noise.at[minute, k]), 2)
            rows.append(row)
    clips = pd.DataFrame(rows, columns=CLIP_FIELDS).sort_values("clip_start_epoch")
    os.makedirs(os.path.dirname(a.clips) or ".", exist_ok=True)
    clips.to_csv(a.clips, index=False)
    plot_timeline(clips, a.hydrophone, gp.pred_global_threshold, a.timeline)
    n_pos = int(clips["global_prediction"].sum()) if len(clips) else 0
    logger.info(f"{a.hydrophone}: {len(clips)} clips, {n_pos} positive -> {a.clips}")
    if not len(clips):
        logger.error(f"{a.hydrophone}: no audio in any chunk of this run.")


if __name__ == "__main__":
    main()
