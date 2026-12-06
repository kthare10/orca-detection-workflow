#!/usr/bin/env python3
"""Score detector output against Pod.Cast labels (AU-PRC), plus a threshold sweep.

Re-implements the methodology of orcahello/ModelEvaluation/score.py rather
than calling it, because that script uses DataFrame.append, which pandas 2
removed:
  - Labels and predictions are quantized into 1 s windows. Second N counts
    if any part of the interval touches N..N+1 (range(floor(start),
    min(ceil(end), int(file_duration)) + 1), as upstream).
  - Overlapping detector windows map to the same second. Upstream's sorted
    set and .loc assignment keep the highest confidence for that second;
    here we take the max explicitly.
  - AU-PRC = sklearn average_precision_score per dataset. OVERALL is the
    simple mean across datasets.
On top of that, a threshold sweep (precision/recall/F1 on the pooled 1 s
windows) for choosing an operating point.
"""

import argparse
import logging
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
import orca_common as oc  # noqa: E402

logger = logging.getLogger("score_validation")


def seconds(start, duration, max_dur):
    low = int(math.floor(start))
    high = min(int(math.ceil(start + duration)), int(max_dur))
    return range(low, high + 1)


def quantize(intervals, max_dur, use_conf):
    n = int(math.ceil(max_dur))
    label, conf = np.zeros(n, dtype=int), np.zeros(n)
    for r in intervals.itertuples(index=False):
        for s in seconds(r.start_time_s, r.duration_s, max_dur):
            if 0 <= s < n:
                label[s] = 1
                if use_conf:
                    conf[s] = max(conf[s], r.confidence)
    return label, conf


def main():
    oc.setup_logging()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--submission", action="append", required=True)
    p.add_argument("--labels", action="append", required=True)
    p.add_argument("--durations", action="append", required=True)
    p.add_argument("--metrics", required=True)
    p.add_argument("--sweep", required=True)
    p.add_argument("--pr-plot", required=True)
    a = p.parse_args()

    from sklearn.metrics import average_precision_score, precision_recall_curve

    sub = pd.concat(pd.read_csv(f, sep="\t") for f in a.submission)
    gt = pd.concat(pd.read_csv(f, sep="\t") for f in a.labels)
    dur = pd.concat(pd.read_csv(f, sep="\t") for f in a.durations).set_index("wav_filename")["duration_s"]

    per_ds, pooled_y, pooled_c = {}, [], []
    for ds, g in gt.groupby("dataset"):
        ys, cs = [], []
        for w, gw in g.groupby("wav_filename"):
            if w not in dur.index:
                continue
            y, _ = quantize(gw, dur[w], use_conf=False)
            _, c = quantize(sub[sub["wav_filename"] == w], dur[w], use_conf=True)
            ys.append(y)
            cs.append(c)
        if ys:
            per_ds[ds] = (np.concatenate(ys), np.concatenate(cs))
            pooled_y.append(per_ds[ds][0])
            pooled_c.append(per_ds[ds][1])

    rows = []
    for ds, (y, c) in per_ds.items():
        rows.append({"dataset": ds, "n_seconds": len(y), "prevalence": round(y.mean(), 4),
                     "AUPRC": round(average_precision_score(y, c), 4)})
    metrics = pd.DataFrame(rows)
    if len(metrics):
        metrics.loc[len(metrics)] = {"dataset": "OVERALL", "n_seconds": int(metrics["n_seconds"].sum()),
                                     "prevalence": round(metrics["prevalence"].mean(), 4),
                                     "AUPRC": round(metrics["AUPRC"].mean(), 4)}
    for path in (a.metrics, a.sweep, a.pr_plot):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    metrics.to_csv(a.metrics, sep="\t", index=False)
    logger.info("\n" + metrics.to_string(index=False))

    y, c = np.concatenate(pooled_y), np.concatenate(pooled_c)
    sweep = []
    for th in np.round(np.arange(0.05, 1.0, 0.05), 2):
        pred = c > th
        tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        sweep.append({"threshold": th, "precision": round(prec, 4), "recall": round(rec, 4),
                      "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn})
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(a.sweep, index=False)
    best = sweep.loc[sweep["f1"].idxmax()]
    logger.info(f"best F1 {best.f1:.3f} at threshold {best.threshold:.2f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    for ds, (yy, cc) in per_ds.items():
        pr, rc, _ = precision_recall_curve(yy, cc)
        ax.plot(rc, pr, label=f"{ds} (AP={average_precision_score(yy, cc):.3f})")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("OrcaHello v1 on Pod.Cast test sets (1 s windows)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.pr_plot, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
