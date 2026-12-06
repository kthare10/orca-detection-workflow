#!/usr/bin/env python3
"""Download one labelled Pod.Cast test set (tar.gz) from the public
acoustic-sandbox bucket, the same archives orcaml's download_datasets.py
uses.

REQUIRED source: validation has no meaning without it. After retries we write
an empty file (so HTCondor does not HOLD the job for a missing output), log
an ERROR and exit non-zero, which fails the job visibly.
"""

import argparse
import logging
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.getcwd())
import orca_common as oc  # noqa: E402

logger = logging.getLogger("fetch_podcast")


def download(url, dest, retries=4, backoff=10.0):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as out:
                expected = int(r.headers.get("Content-Length", 0))
                n = 0
                while chunk := r.read(1 << 20):
                    out.write(chunk)
                    n += len(chunk)
            if expected and n != expected:
                raise IOError(f"short read {n}/{expected} bytes")
            return n
        except Exception as e:
            wait = backoff * (2 ** attempt)
            logger.warning(f"download failed ({e}); retry {attempt + 1}/{retries} in {wait:.0f}s")
            time.sleep(wait)
    raise RuntimeError(f"giving up on {url}")


def main():
    oc.setup_logging()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--key", required=True, help="object key in the bucket")
    p.add_argument("--bucket", default="acoustic-sandbox")
    p.add_argument("--output", required=True)
    a = p.parse_args()

    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    url = f"{oc.bucket_url(a.bucket)}/{a.key}"
    logger.info(f"Downloading {url}")
    try:
        n = download(url, a.output)
    except Exception as e:
        open(a.output, "wb").close()
        logger.error(f"Pod.Cast test set unavailable: {e}")
        sys.exit(1)
    logger.info(f"Wrote {a.output} ({n / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
