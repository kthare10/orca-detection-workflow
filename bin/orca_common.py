"""Shared helpers for the orca-detection workflow wrappers.

This file is NOT a transformation. It is registered in the Replica Catalog and
declared as an input of every job that needs it, so Pegasus stages it into the
job's working directory; wrappers import it after putting ``os.getcwd()`` on
``sys.path``.
"""

import csv
import io
import json
import logging
import os
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

logger = logging.getLogger("orca_common")

S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
S3_REGION = "us-west-2"
# Inside the container these are set by %environment; locally they can be
# overridden for testing.
ORCAHELLO_SRC = os.environ.get("ORCAHELLO_SRC", "/opt/orcahello/InferenceSystem/src")
ORCAHELLO_MODEL_DIR = os.environ.get("ORCAHELLO_MODEL_DIR", "/opt/orcahello-model")


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


# ---------------------------------------------------------------- time helpers
def utc_iso(epoch):
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_tag(epoch):
    """Compact UTC tag used in file names, e.g. 20241102T165200Z."""
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# ----------------------------------------------------------------- HTTP / S3
def http_get(url, timeout=60, retries=4, backoff=5.0):
    """GET a URL with exponential backoff. Raises the last error on failure."""
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            # 403/404 are not transient on a public bucket: don't burn retries.
            if e.code in (403, 404):
                raise
            last = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = e
        wait = backoff * (2 ** attempt)
        logger.warning(f"GET {url} failed ({last}); retry {attempt + 1}/{retries} in {wait:.0f}s")
        time.sleep(wait)
    raise last


def bucket_url(bucket):
    return f"https://{bucket}.s3.{S3_REGION}.amazonaws.com"


def list_hls_folders(bucket, hydrophone, start_after_epoch):
    """Return sorted int folder timestamps under <hydrophone>/hls/.

    Anonymous ListObjectsV2 with a delimiter. Folder names are 10-digit Unix
    timestamps, so lexical ``start-after`` equals numeric order and lets us
    skip years of history without paginating through it.
    """
    prefix = f"{hydrophone}/hls/"
    folders, token = [], None
    while True:
        params = {"list-type": "2", "prefix": prefix, "delimiter": "/"}
        if token:
            params["continuation-token"] = token
        else:
            params["start-after"] = f"{prefix}{int(start_after_epoch)}"
        xml = http_get(f"{bucket_url(bucket)}/?{urllib.parse.urlencode(params)}")
        root = ET.fromstring(xml)
        for cp in root.iter(f"{S3_NS}CommonPrefixes"):
            name = cp.find(f"{S3_NS}Prefix").text.rstrip("/").split("/")[-1]
            if name.isdigit():
                folders.append(int(name))
        truncated = root.find(f"{S3_NS}IsTruncated")
        if truncated is not None and truncated.text == "true":
            token = root.find(f"{S3_NS}NextContinuationToken").text
        else:
            break
    return sorted(set(folders))


def parse_m3u8(text):
    """Minimal HLS media-playlist parser -> list of (uri, duration_s)."""
    segments, duration = [], None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#EXTINF:"):
            duration = float(line[len("#EXTINF:"):].split(",")[0])
        elif line and not line.startswith("#"):
            if duration is not None:
                segments.append((line, duration))
            duration = None
    return segments


# ---------------------------------------------------------------- tar helpers
def write_tar(path, members, json_members=None, text_members=None):
    """Write an uncompressed tar.

    members: list of (arcname, local_path); json_members / text_members:
    dict arcname -> object / str. Audio is already compressed, so no gzip.
    """
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with tarfile.open(path, "w") as tar:
        for arcname, local in members:
            tar.add(local, arcname=arcname)
        for arcname, obj in (json_members or {}).items():
            _add_bytes(tar, arcname, json.dumps(obj, indent=2).encode())
        for arcname, s in (text_members or {}).items():
            _add_bytes(tar, arcname, s.encode())


def _add_bytes(tar, arcname, data):
    info = tarfile.TarInfo(arcname)
    info.size = len(data)
    info.mtime = int(time.time())
    tar.addfile(info, io.BytesIO(data))


def extract_tar(path, dest):
    """Extract with the 'data' filter (no absolute paths, links or devices)."""
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(path, "r:*") as tar:
        tar.extractall(dest, filter="data")
    return dest


def read_manifest(dest, name):
    p = os.path.join(dest, name)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def write_csv(path, fieldnames, rows):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------- detector model
def load_detector(config_path, model_dir=None, threads=1):
    """Load OrcaHello SRKW detector v1 from local safetensors on CPU.

    The weights are baked into the container at build time (HF_HUB_OFFLINE=1
    at runtime), so hundreds of parallel jobs never hit the HuggingFace Hub.
    Device/precision are forced to cpu/float32 so results are identical on
    every worker regardless of what accelerator happens to be visible.
    Returns (model, DetectorInferenceConfig, GlobalPredictionConfig).
    """
    import sys

    import torch
    import yaml
    from safetensors.torch import load_file

    if ORCAHELLO_SRC not in sys.path:
        sys.path.insert(0, ORCAHELLO_SRC)
    from model import DetectorInferenceConfig  # noqa: E402
    from model.inference import OrcaHelloSRKWDetectorV1  # noqa: E402

    torch.set_num_threads(max(1, int(threads)))
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)
    cfg.setdefault("model", {})
    cfg["model"]["device"] = "cpu"
    cfg["model"]["precision"] = "float32"

    model_dir = model_dir or ORCAHELLO_MODEL_DIR
    weights = os.path.join(model_dir, "model.safetensors")
    if not os.path.exists(weights):
        raise FileNotFoundError(f"model weights not found: {weights}")
    model = OrcaHelloSRKWDetectorV1(cfg)
    model.load_state_dict(load_file(weights))
    model.eval()
    inf_cfg = DetectorInferenceConfig.from_dict(cfg)
    return model, inf_cfg, inf_cfg.global_prediction


def aggregate(segment_rows, gp_config):
    """Upstream file-level aggregation over saved per-window confidences."""
    import sys

    if ORCAHELLO_SRC not in sys.path:
        sys.path.insert(0, ORCAHELLO_SRC)
    from model.prediction import aggregate_predictions
    from model.types import SegmentPrediction

    preds = [
        SegmentPrediction(
            start_time_s=float(r["seg_start_s"]),
            duration_s=float(r["seg_duration_s"]),
            confidence=float(r["confidence"]),
        )
        for r in segment_rows
    ]
    return aggregate_predictions(preds, gp_config)
