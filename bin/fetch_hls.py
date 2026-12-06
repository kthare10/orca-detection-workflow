#!/usr/bin/env python3
"""Fetch the Orcasound HLS segments covering one (hydrophone, time chunk).

Reads the public audio-orcasound-net bucket anonymously (no credentials):
  <hydrophone>/hls/<folder_unix_ts>/live.m3u8 + liveNNN.ts (~10 s AAC each)

A folder is named for the time its stream started and can run for anywhere
from a few hours to a day, so the chunk [start, end) is covered by the newest
folder that started at or before `start` plus every folder that started
inside the chunk. A segment's absolute time is
folder_ts + audio_offset + the summed durations of the segments before it.
`audio_offset` is the stream-start delay that orca-hls-utils also applies.

The tar holds the .ts files and a manifest.json with each segment's UTC start.

Failure policy (best-effort source): hydrophones go offline routinely. After
the retries are exhausted we still write a (possibly empty) tar, log an ERROR
and exit 0. Downstream jobs pass the empty chunk through, and the
cross-hydrophone aggregation fails only if every hydrophone came back empty.
"""

import argparse
import logging
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.getcwd())
import orca_common as oc  # noqa: E402

logger = logging.getLogger("fetch_hls")

# Search this far back for the folder that contains `start`. Folders observed
# in the bucket run 6-24 h; a week leaves a wide margin for long streams.
FOLDER_LOOKBACK_S = 7 * 86400


def select_segments(bucket, hydrophone, t0, t1, audio_offset):
    folders = oc.list_hls_folders(bucket, hydrophone, t0 - FOLDER_LOOKBACK_S)
    before = [f for f in folders if f <= t0]
    inside = [f for f in folders if t0 < f < t1]
    candidates = ([before[-1]] if before else []) + inside
    logger.info(f"{len(folders)} folders listed; candidates for chunk: {candidates}")

    selected = []
    for folder in candidates:
        base = f"{oc.bucket_url(bucket)}/{hydrophone}/hls/{folder}"
        try:
            playlist = oc.http_get(f"{base}/live.m3u8").decode("utf-8", "replace")
        except Exception as e:  # missing playlist = dead folder; keep going
            logger.warning(f"no playlist for folder {folder}: {e}")
            continue
        t = folder + audio_offset
        for uri, dur in oc.parse_m3u8(playlist):
            seg_start, seg_end = t, t + dur
            t = seg_end
            if seg_end <= t0:
                continue
            if seg_start >= t1:
                break
            selected.append(
                {"folder": folder, "uri": uri, "url": f"{base}/{uri}",
                 "start": round(seg_start, 6), "duration": dur}
            )
    return selected


def main():
    oc.setup_logging()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--hydrophone", required=True, help="e.g. rpi_bush_point")
    p.add_argument("--start", type=int, required=True, help="chunk start (Unix s, UTC)")
    p.add_argument("--end", type=int, required=True, help="chunk end (Unix s, UTC)")
    p.add_argument("--bucket", default="audio-orcasound-net")
    p.add_argument("--audio-offset", type=float, default=2.0)
    p.add_argument("--download-threads", type=int, default=8)
    p.add_argument("--output", required=True, help="output tar")
    a = p.parse_args()

    logger.info(f"{a.hydrophone}: {oc.utc_iso(a.start)} -> {oc.utc_iso(a.end)} from s3://{a.bucket}")
    manifest = {"hydrophone": a.hydrophone, "start": a.start, "end": a.end,
                "bucket": a.bucket, "status": "ok", "segments": []}
    members = []
    with tempfile.TemporaryDirectory() as tmp:
        try:
            segs = select_segments(a.bucket, a.hydrophone, a.start, a.end, a.audio_offset)
        except Exception as e:
            logger.error(f"listing/playlist failed for {a.hydrophone} after retries: {e}")
            segs, manifest["status"] = [], f"error: {e}"

        def download(s):
            local_name = f"{s['folder']}_{s['uri']}"
            local = os.path.join(tmp, local_name)
            try:
                data = oc.http_get(s["url"])
            except Exception as e:
                logger.warning(f"skip {s['url']}: {e}")
                return None
            with open(local, "wb") as fh:
                fh.write(data)
            return local_name, local

        # ~110 KB per segment: latency-bound, so a small thread pool gives a
        # near-linear speedup without hammering the bucket.
        with ThreadPoolExecutor(max_workers=a.download_threads) as pool:
            results = list(pool.map(download, segs))
        failed = 0
        for s, res in zip(segs, results):
            if res is None:
                failed += 1
                continue
            members.append(res)
            manifest["segments"].append({k: s[k] for k in ("folder", "uri", "start", "duration")}
                                        | {"file": res[0]})
        if segs and failed:
            logger.warning(f"{failed}/{len(segs)} segments failed to download")

        if not manifest["segments"]:
            if manifest["status"] == "ok":
                manifest["status"] = "empty"
            logger.error(
                f"No audio for {a.hydrophone} in {oc.utc_iso(a.start)}..{oc.utc_iso(a.end)} "
                f"(hydrophone offline or not yet uploaded). Writing an empty chunk."
            )
        oc.write_tar(a.output, members, json_members={"manifest.json": manifest})

    n = len(manifest["segments"])
    secs = sum(s["duration"] for s in manifest["segments"])
    logger.info(f"Wrote {a.output}: {n} segments, {secs / 60:.1f} min of audio")


if __name__ == "__main__":
    main()
