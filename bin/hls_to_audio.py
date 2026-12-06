#!/usr/bin/env python3
"""Decode a fetched HLS chunk into fixed-length, UTC-aligned FLAC clips.

- Contiguous segments (gap <= 0.5 s) are concatenated byte-wise (valid for
  MPEG-TS) and decoded with ffmpeg in one pass. That avoids the AAC priming
  clicks that per-segment decoding leaves at every 10 s boundary. If a run
  fails to decode (typically a truncated last segment), we fall back to
  decoding segment by segment and dropping the bad ones.
- Audio keeps its native sample rate and is downmixed to mono. The detector
  resamples to 20 kHz itself, and the noise branch needs the full band.
- The audio is trimmed to [start, end) so neighbouring chunks never overlap,
  then cut on multiples of --clip-s in epoch time. Clip names therefore fall
  on round minutes. Partial clips shorter than --min-clip-s are dropped.
- Output: tar of FLAC clips plus clips.json (name, utc start, duration, sr).
  FLAC is lossless and about half the size of WAV. Both downstream consumers
  (detector, noise) read it through soundfile.
"""

import argparse
import logging
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.getcwd())
import orca_common as oc  # noqa: E402

logger = logging.getLogger("hls_to_audio")
GAP_TOL_S = 0.5


def ffmpeg_decode(ts_path, wav_path):
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
           "-i", ts_path, "-ac", "1", "-c:a", "pcm_s16le", wav_path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[-500:])
    return sf.read(wav_path, dtype="float32")


def group_runs(segments):
    """Sort by start, drop overlaps (stream restarts), split on gaps."""
    runs, cur, cur_end = [], [], None
    for s in sorted(segments, key=lambda s: s["start"]):
        if cur_end is not None and s["start"] < cur_end - 1.0:
            continue  # duplicate coverage from an overlapping folder
        if cur and s["start"] - cur_end > GAP_TOL_S:
            runs.append(cur)
            cur = []
        cur.append(s)
        cur_end = s["start"] + s["duration"]
    if cur:
        runs.append(cur)
    return runs


def decode_run(run, src_dir, tmp):
    """Return (audio float32 mono, sr, start_epoch) for a contiguous run."""
    cat = os.path.join(tmp, "run.ts")
    with open(cat, "wb") as out:
        for s in run:
            with open(os.path.join(src_dir, s["file"]), "rb") as fh:
                out.write(fh.read())
    try:
        audio, sr = ffmpeg_decode(cat, os.path.join(tmp, "run.wav"))
        return audio, sr, run[0]["start"]
    except RuntimeError as e:
        logger.warning(f"run decode failed ({e}); falling back to per-segment decode")

    # Per-segment fallback: decode each segment and stitch the good ones
    # together. Any gap left by a dropped segment is filled with silence so
    # the timestamps that follow stay correct.
    pieces, sr, t_start = [], None, None
    for s in run:
        try:
            a, r = ffmpeg_decode(os.path.join(src_dir, s["file"]), os.path.join(tmp, "seg.wav"))
        except RuntimeError as e:
            logger.warning(f"drop undecodable segment {s['file']}: {e}")
            continue
        if sr is None:
            sr, t_start, pos = r, s["start"], s["start"]
        gap = int(round((s["start"] - pos) * sr))
        if gap > 0:
            pieces.append(np.zeros(gap, dtype="float32"))
        pieces.append(a)
        pos = s["start"] + len(a) / sr
    if not pieces:
        return None, None, None
    return np.concatenate(pieces), sr, t_start


def main():
    oc.setup_logging()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", required=True, help="tar from fetch_hls")
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--end", type=float, required=True)
    p.add_argument("--clip-s", type=int, default=60)
    p.add_argument("--min-clip-s", type=float, default=10.0)
    p.add_argument("--output", required=True, help="output tar of FLAC clips")
    a = p.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        src = oc.extract_tar(a.input, os.path.join(tmp, "src"))
        manifest = oc.read_manifest(src, "manifest.json") or {}
        hyd = manifest.get("hydrophone", "unknown")
        segments = manifest.get("segments", [])
        clip_dir = os.path.join(tmp, "clips")
        os.makedirs(clip_dir)
        clips, members = [], []

        for run in group_runs(segments):
            audio, sr, t_run = decode_run(run, src, tmp)
            if audio is None:
                continue
            # trim to the chunk window
            lo = max(0, int(math.ceil((a.start - t_run) * sr)))
            hi = min(len(audio), int(math.floor((a.end - t_run) * sr)))
            if hi <= lo:
                continue
            audio, t_run = audio[lo:hi], t_run + lo / sr
            t_run_end = t_run + len(audio) / sr

            # epoch-aligned clip boundaries
            b = math.floor(t_run / a.clip_s) * a.clip_s
            while b < t_run_end:
                c0, c1 = max(b, t_run), min(b + a.clip_s, t_run_end)
                if c1 - c0 >= a.min_clip_s:
                    i0, i1 = int(round((c0 - t_run) * sr)), int(round((c1 - t_run) * sr))
                    name = f"{hyd}_{oc.utc_tag(int(round(c0)))}.flac"
                    path = os.path.join(clip_dir, name)
                    sf.write(path, audio[i0:i1], sr, subtype="PCM_16")
                    clips.append({"clip": name, "start": round(c0, 3),
                                  "duration": round((i1 - i0) / sr, 3), "sample_rate": sr})
                    members.append((name, path))
                b += a.clip_s

        if not clips:
            logger.error(f"No decodable audio for {hyd} in this chunk; writing empty clip set.")
        oc.write_tar(a.output, members, json_members={
            "clips.json": {"hydrophone": hyd, "start": a.start, "end": a.end, "clips": clips}})

    total = sum(c["duration"] for c in clips)
    logger.info(f"Wrote {a.output}: {len(clips)} clips, {total / 60:.1f} min")


if __name__ == "__main__":
    main()
