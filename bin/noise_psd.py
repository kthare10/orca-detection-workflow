#!/usr/bin/env python3
"""Ship-noise branch: PSD + broadband levels per clip via orcasound_noise.

This calls orcasound_noise.pipeline.acoustic_util.wav_to_array, the same
function (and the same transforms=[]) that ambient-sound-analysis's
NoiseAnalysisPipeline uses. The difference is that it runs on the clips this
workflow already fetched instead of downloading the audio a second time.

Outputs (one row per --delta-t seconds):
  broadband parquet: bb (all frequencies), comm_bb (1-6 kHz, where orcas
                     call), ship_bb (1-500 Hz, ship noise)
  PSD parquet:       1/N-octave band levels (--bands, default 3 = third-octave)

Levels are dB re full scale (ref=1). They are not calibrated to pressure:
compare them within one hydrophone, not across hydrophones.
"""

import argparse
import logging
import os
import sys
import tempfile
from datetime import datetime, timezone

import pandas as pd

sys.path.insert(0, os.getcwd())
import orca_common as oc  # noqa: E402

logger = logging.getLogger("noise_psd")


def main():
    oc.setup_logging()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", required=True, help="clip tar from hls_to_audio")
    p.add_argument("--delta-t", type=int, default=60, help="seconds per output row")
    p.add_argument("--delta-f", type=int, default=10, help="Hz per FFT bin")
    p.add_argument("--bands", type=int, default=3, help="octave subdivisions (1,3,6,12,24)")
    p.add_argument("--broadband", required=True)
    p.add_argument("--psd", required=True)
    a = p.parse_args()

    from orcasound_noise.pipeline.acoustic_util import wav_to_array

    with tempfile.TemporaryDirectory() as tmp:
        src = oc.extract_tar(a.input, os.path.join(tmp, "src"))
        meta = oc.read_manifest(src, "clips.json") or {}
        hyd, clips = meta.get("hydrophone", "unknown"), meta.get("clips", [])
        bb_parts, psd_parts = [], []
        for c in clips:
            # Clip starts carry ms offsets from HLS segment alignment. Snap
            # t0 to the whole second, otherwise the clip's last frames spill
            # into an extra, almost empty resample bin past its end.
            t0_epoch = round(c["start"])
            t0 = datetime.fromtimestamp(t0_epoch, tz=timezone.utc).replace(tzinfo=None)
            t_end = pd.Timestamp(datetime.fromtimestamp(t0_epoch + c["duration"], tz=timezone.utc)
                                 .replace(tzinfo=None))
            try:
                psd_df, bb_df = wav_to_array(os.path.join(src, c["clip"]), t0=t0,
                                             delta_t=a.delta_t, delta_f=a.delta_f,
                                             transforms=[], bands=a.bands)
            except Exception as e:
                logger.warning(f"noise computation failed on {c['clip']}: {e}")
                continue
            bb_parts.append(bb_df.loc[bb_df.index < t_end, ["bb", "comm_bb", "ship_bb"]])
            psd_parts.append(psd_df.loc[psd_df.index < t_end])

    for path in (a.broadband, a.psd):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    if bb_parts:
        bb = pd.concat(bb_parts).sort_index()
        psd = pd.concat(psd_parts).sort_index()
        psd.columns = [f"{float(col):.1f}" for col in psd.columns]
    else:
        logger.error(f"No clips for {hyd}; writing empty noise tables.")
        bb = pd.DataFrame(columns=["bb", "comm_bb", "ship_bb"],
                          index=pd.DatetimeIndex([], name="time_utc"))
        psd = pd.DataFrame(index=pd.DatetimeIndex([], name="time_utc"))
    for df in (bb, psd):
        df.index.name = "time_utc"
        df.insert(0, "hydrophone", hyd)
    bb.to_parquet(a.broadband)
    psd.to_parquet(a.psd)
    logger.info(f"Wrote {a.broadband} ({len(bb)} rows) and {a.psd}")


if __name__ == "__main__":
    main()
