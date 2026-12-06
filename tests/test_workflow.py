"""Offline unit tests: playlist parsing, segment grouping, scoring maths, DAG shape.

Run from the workflow root:  pytest -q tests/
"""

import os
import subprocess
import sys
from collections import Counter

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bin"))

import orca_common as oc  # noqa: E402
from hls_to_audio import group_runs  # noqa: E402
from score_validation import quantize, seconds  # noqa: E402


def test_parse_m3u8():
    text = ("#EXTM3U\n#EXT-X-TARGETDURATION:11\n#EXTINF:10.005189,\nlive000.ts\n"
            "#EXTINF:10.0051,\nlive001.ts\n#EXT-X-ENDLIST\n")
    assert oc.parse_m3u8(text) == [("live000.ts", 10.005189), ("live001.ts", 10.0051)]


def seg(start, dur=10.0, f=None):
    return {"start": start, "duration": dur, "file": f or f"s{start}"}


def test_group_runs_splits_on_gap_and_drops_overlap():
    segs = [seg(0), seg(10), seg(20), seg(45), seg(55), seg(50.5)]  # gap at 30-45, 50.5 overlaps
    runs = group_runs(segs)
    assert [[s["start"] for s in r] for r in runs] == [[0, 10, 20], [45, 55]]


def test_seconds_matches_upstream_inclusive_rule():
    # upstream: range(floor(start), min(ceil(end), int(max)) + 1)
    assert list(seconds(1.2, 2.0, 60)) == [1, 2, 3, 4]
    assert list(seconds(58.5, 3.0, 60)) == [58, 59, 60]  # clipped to int(max) (inclusive)


def test_quantize_takes_max_confidence_per_second():
    sub = pd.DataFrame({"start_time_s": [0.0, 2.0], "duration_s": [3.0, 3.0],
                        "confidence": [0.2, 0.9]})
    _, conf = quantize(sub, 6.0, use_conf=True)
    assert conf[2] == pytest.approx(0.9) and conf[3] == pytest.approx(0.9)
    assert conf[0] == pytest.approx(0.2) and len(conf) == 6


def test_aggregate_encounters_merges_and_links(tmp_path):
    from aggregate_encounters import find_encounters, link_encounters
    rows = []
    for h, starts in [("rpi_a", [0, 60, 120, 3600]), ("rpi_b", [1800])]:
        for s in starts:
            rows.append({"hydrophone": h, "clip_start_epoch": s, "global_prediction": 1,
                         "global_confidence": 0.8, "ship_bb": -60.0, "comm_bb": -58.0})
    enc = find_encounters(pd.DataFrame(rows), gap_s=600, clip_s=60)
    assert len(enc) == 3  # rpi_a 0-180 merged, rpi_a 3600 separate, rpi_b 1800
    first = enc.iloc[0]
    assert first.hydrophone == "rpi_a" and first.n_pos_clips == 3 and first.duration_min == 3.0
    links = link_encounters(enc, window_s=6 * 3600)
    assert set(zip(links.hydrophone_a, links.hydrophone_b)) == {("rpi_a", "rpi_b"), ("rpi_b", "rpi_a")}


def gen(tmp_path, *args):
    out = tmp_path / "wf.yml"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "workflow_generator.py"),
                        "-o", str(out), *args], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return yaml.safe_load(out.read_text())


def test_test_mode_dag(tmp_path):
    w = gen(tmp_path, "--test")
    names = Counter(j["name"] for j in w["jobs"])
    assert names["fetch_hls"] == 2 and names["detect_podcast"] == 2 and names["generate_report"] == 1
    ids = [j["id"] for j in w["jobs"]]
    assert len(ids) == len(set(ids))
    # no transformation name may equal an output directory
    dirs = {u["lfn"].split("/")[0] for j in w["jobs"] for u in j["uses"] if "/" in u["lfn"]}
    assert not (set(names) & dirs)
    # every output has exactly one producer
    outs = Counter(u["lfn"] for j in w["jobs"] for u in j["uses"] if u["type"] == "output")
    assert max(outs.values()) == 1


def test_no_args_defaults_to_demo_backfill(tmp_path):
    w = gen(tmp_path)
    names = Counter(j["name"] for j in w["jobs"])
    # 3 hydrophones x 8 one-hour chunks, noise on, validation (rounds 1-2) on
    assert names["fetch_hls"] == 24 and names["noise_psd"] == 24
    assert names["site_summary"] == 3 and names["detect_podcast"] == 2
    assert names["generate_report"] == 1


@pytest.mark.parametrize("extra", [[], ["--mode", "realtime", "--now", "1796458800"],
                                   ["--validation-only"],
                                   ["--start", "2024-11-02T00:00Z", "--end", "2024-11-02T02:00Z"]])
def test_no_argument_contains_whitespace(tmp_path, extra):
    # Pegasus splits job arguments on whitespace; a space would break argparse.
    w = gen(tmp_path, *extra)
    bad = [(j["id"], x) for j in w["jobs"] for x in j["arguments"]
           if isinstance(x, str) and any(c.isspace() for c in x)]
    assert not bad


def test_backfill_chunking_and_skip_noise(tmp_path):
    w = gen(tmp_path, "--start", "2024-11-02T00:00Z", "--end", "2024-11-02T03:00Z",
            "--hydrophones", "rpi_bush_point", "rpi_orcasound_lab", "--skip-noise",
            "--validation", "off")
    names = Counter(j["name"] for j in w["jobs"])
    assert names["fetch_hls"] == 6 and "noise_psd" not in names and "fetch_podcast" not in names


def realtime_window(tmp_path, now):
    w = gen(tmp_path, "--mode", "realtime", "--now", str(now), "--hydrophones", "rpi_bush_point")
    fetch = next(j for j in w["jobs"] if j["name"] == "fetch_hls")
    a = fetch["arguments"]
    return int(a[a.index("--start") + 1]), int(a[a.index("--end") + 1])


def test_realtime_windows_tile_despite_cron_jitter(tmp_path):
    base = 1796457600  # a top-of-hour epoch
    w1 = realtime_window(tmp_path, base + 20 * 60)            # fires on time at :20
    w2 = realtime_window(tmp_path, base + 3600 + 23 * 60)     # next hour, 3 min late
    assert w1[1] - w1[0] == 3600 and w2[0] == w1[1]
    names = Counter(j["name"] for j in gen(tmp_path, "--mode", "realtime", "--now", str(base))["jobs"])
    assert "fetch_podcast" not in names  # validation auto-off in realtime


def test_realtime_alert_since_is_window_start(tmp_path):
    base = 1796457600
    w = gen(tmp_path, "--mode", "realtime", "--now", str(base + 1200), "--hydrophones", "rpi_bush_point")
    agg = next(j for j in w["jobs"] if j["name"] == "aggregate_encounters")
    a = agg["arguments"]
    assert int(float(a[a.index("--alert-since") + 1])) == base - 3600


def test_noise_effect_quintiles():
    from aggregate_encounters import noise_effect
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"hydrophone": "rpi_a", "ship_bb": rng.normal(-60, 3, 200),
                       "comm_bb": -58.0, "global_prediction": rng.integers(0, 2, 200)})
    ne = noise_effect(df)
    assert list(ne.ship_bb_quintile) == [1, 2, 3, 4, 5] and ne.n_clips.sum() == 200
