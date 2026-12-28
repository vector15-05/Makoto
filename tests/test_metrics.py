import json
import os

import pytest

from makoto.metrics import MAX_METRICS_BYTES, MetricsError, load_metrics, parse_metrics
from makoto.schemas import MetricUnit

GOOD = {"metric_name": "acc", "metric_value": 0.984, "metric_unit": "fraction", "peak_vram_gb": 1.5}
EXPECTED = {"metric_name": "acc", "metric_unit": MetricUnit.FRACTION}


def parse(**changes):
    return parse_metrics(json.dumps({**GOOD, **changes}), **EXPECTED)


def test_valid_metrics(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(GOOD))
    metrics = load_metrics(path, **EXPECTED)
    assert metrics.metric_value == 0.984
    assert metrics.metric_unit is MetricUnit.FRACTION
    assert metrics.peak_vram_gb == 1.5


@pytest.mark.parametrize("value", [0, 1])
def test_fraction_limits_are_valid(value):
    assert parse(metric_value=value).metric_value == value


def test_percent_and_raw_values_may_exceed_one():
    for unit in (MetricUnit.PERCENT, MetricUnit.RAW):
        raw = json.dumps({**GOOD, "metric_value": 98.4, "metric_unit": unit.value})
        assert parse_metrics(raw, metric_name="acc", metric_unit=unit).metric_value == 98.4


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"metric_name": "loss"}, "metric_name"),
        ({"metric_unit": "percent"}, "metric_unit"),
        ({"metric_unit": None}, "metric_unit"),
        ({"metric_unit": ["fraction"]}, "metric_unit"),
        ({"metric_value": 98.4}, "0 to 1"),
        ({"metric_value": -0.01}, "0 to 1"),
        ({"metric_value": float("nan")}, "finite"),
        ({"metric_value": float("inf")}, "finite"),
        ({"metric_value": float("-inf")}, "finite"),
        ({"metric_value": 10**400}, "finite"),
        ({"metric_value": "0.984"}, "number"),
        ({"metric_value": True}, "number"),
        ({"metric_value": None}, "number"),
        ({"peak_vram_gb": -1}, "negative"),
        ({"peak_vram_gb": float("nan")}, "finite"),
    ],
)
def test_bad_values_are_rejected(changes, message):
    with pytest.raises(MetricsError, match=message):
        parse(**changes)


@pytest.mark.parametrize("key", GOOD)
def test_missing_keys_are_rejected(key):
    data = {k: v for k, v in GOOD.items() if k != key}
    with pytest.raises(MetricsError, match=key):
        parse_metrics(json.dumps(data), **EXPECTED)


@pytest.mark.parametrize("raw", ["", "{", "[]", "1", b"\xff\xfe\xfa", "[" * 50_000])
def test_malformed_files_are_rejected(raw):
    with pytest.raises(MetricsError):
        parse_metrics(raw, **EXPECTED)


def test_missing_file_is_rejected(tmp_path):
    with pytest.raises(MetricsError, match="missing"):
        load_metrics(tmp_path / "metrics.json", **EXPECTED)


def test_oversized_file_is_rejected(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(GOOD) + " " * MAX_METRICS_BYTES)
    with pytest.raises(MetricsError, match="too large"):
        load_metrics(path, **EXPECTED)


def test_links_pipes_and_folders_are_rejected(tmp_path):
    real = tmp_path / "real.json"
    real.write_text(json.dumps(GOOD))
    (tmp_path / "link").symlink_to(real)
    os.mkfifo(tmp_path / "pipe")
    (tmp_path / "folder").mkdir()
    for name in ("link", "pipe", "folder"):
        with pytest.raises(MetricsError, match="regular file"):
            load_metrics(tmp_path / name, **EXPECTED)
