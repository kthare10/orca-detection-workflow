#!/usr/bin/env python3
"""Run the OrcaHello SRKW detector over one chunk of clips.

Output 1, segments CSV: one row per detector window (3 s window, 2 s hop by
default), holding the raw call probability with NO thresholding. Thresholds
and aggregation are applied downstream (site_summary), so retuning them never
reruns inference.

Output 2, spectrogram tar: PNGs for the clips that the default upstream rule
calls positive (mean of the top 2 windows >= 0.6). They are rendered here
because this is the last job that still has the audio, which keeps the DAG
static.
"""

import argparse
import logging
import os
import sys
import tempfile
import time

sys.path.insert(0, os.getcwd())
import orca_common as oc  # noqa: E402

logger = logging.getLogger("detect_srkw")

SEG_FIELDS = ["hydrophone", "clip", "clip_start_utc", "clip_start_epoch",
              "seg_start_s", "seg_duration_s", "seg_start_utc", "confidence"]


def render_spectrogram(audio_path, png_path, title, seg_rows, local_threshold):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import soundfile as sf
    from scipy.signal import spectrogram

    y, sr = sf.read(audio_path, dtype="float32")
    f, t, sxx = spectrogram(y, fs=sr, nperseg=2048, noverlap=1536)
    del y
    # Keep only 0-12 kHz and draw a raster (imshow): pcolormesh on a full-band
    # 48 kHz clip builds millions of mesh cells and pushed one job past 6 GB.
    fmax = min(12000.0, sr / 2)
    keep = f <= fmax
    db = (10 * np.log10(sxx[keep] + 1e-12)).astype(np.float32)
    del sxx
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True,
                                  gridspec_kw={"height_ratios": [4, 1]})
    ax.imshow(db, origin="lower", aspect="auto", cmap="magma", interpolation="nearest",
              extent=[float(t[0]), float(t[-1]), 0.0, fmax / 1000.0])
    ax.set_ylabel("kHz")
    ax.set_title(title)
    xs = [float(r["seg_start_s"]) + float(r["seg_duration_s"]) / 2 for r in seg_rows]
    ys = [float(r["confidence"]) for r in seg_rows]
    ax2.plot(xs, ys, "o-", ms=3)
    ax2.axhline(local_threshold, ls="--", lw=0.8, color="grey")
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("P(call)")
    ax2.set_xlabel("seconds")
    fig.tight_layout()
    fig.savefig(png_path, dpi=90)
    plt.close(fig)


def main():
    oc.setup_logging()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", required=True, help="clip tar from hls_to_audio")
    p.add_argument("--model-config", required=True, help="detector config YAML")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--segments", required=True, help="output segments CSV")
    p.add_argument("--spectrograms", required=True, help="output PNG tar")
    p.add_argument("--max-spectrograms", type=int, default=30)
    a = p.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        src = oc.extract_tar(a.input, os.path.join(tmp, "src"))
        meta = oc.read_manifest(src, "clips.json") or {}
        hyd, clips = meta.get("hydrophone", "unknown"), meta.get("clips", [])
        rows, pngs = [], []

        if clips:
            model, inf_cfg, gp_cfg = oc.load_detector(a.model_config, threads=a.threads)
            t_wall, audio_s = time.perf_counter(), 0.0
            for c in clips:
                path = os.path.join(src, c["clip"])
                try:
                    res = model.detect_srkw_from_file(path, config=inf_cfg)
                except Exception as e:  # one bad clip must not sink the chunk
                    logger.warning(f"inference failed on {c['clip']}: {e}")
                    continue
                audio_s += c["duration"]
                clip_rows = [{
                    "hydrophone": hyd, "clip": c["clip"],
                    "clip_start_utc": oc.utc_iso(c["start"]), "clip_start_epoch": c["start"],
                    "seg_start_s": round(sp.start_time_s, 3),
                    "seg_duration_s": round(sp.duration_s, 3),
                    "seg_start_utc": oc.utc_iso(c["start"] + sp.start_time_s),
                    "confidence": round(float(sp.confidence), 5),
                } for sp in res.segment_predictions]
                rows.extend(clip_rows)

                _, gpred, gconf = oc.aggregate(clip_rows, gp_cfg)
                if gpred and len(pngs) < a.max_spectrograms:
                    png = os.path.join(tmp, c["clip"].rsplit(".", 1)[0] + ".png")
                    render_spectrogram(path, png,
                                       f"{hyd}  {oc.utc_iso(c['start'])}  global_conf={gconf:.2f}",
                                       clip_rows, gp_cfg.pred_local_threshold)
                    pngs.append((os.path.basename(png), png))
            el = time.perf_counter() - t_wall
            logger.info(f"{len(clips)} clips, {audio_s / 60:.1f} min audio in {el:.1f}s "
                        f"({audio_s / max(el, 1e-9):.0f}x realtime); {len(pngs)} positive clips")
        else:
            logger.error(f"No clips for {hyd} in this chunk; writing empty detections.")

        oc.write_csv(a.segments, SEG_FIELDS, rows)
        oc.write_tar(a.spectrograms, pngs)
    logger.info(f"Wrote {a.segments} ({len(rows)} windows) and {a.spectrograms}")


if __name__ == "__main__":
    main()
