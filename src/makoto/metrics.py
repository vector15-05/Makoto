"""Read and check the metrics.json written by an experiment (PRD section 9).

The file comes from untrusted code, so nothing about it is taken for granted.
"""

import json
import math
from pathlib import Path
from typing import Any

from makoto.schemas import MetricUnit, Model

MAX_METRICS_BYTES = 64 * 1024


class MetricsError(ValueError):
    """The metrics are missing or invalid. The runner reports `invalid_metrics`."""


class Metrics(Model):
    metric_name: str
    metric_value: float
    metric_unit: MetricUnit
    peak_vram_gb: float


def load_metrics(path: Path, *, metric_name: str, metric_unit: MetricUnit) -> Metrics:
    # The experiment controls this path: a link could point at a host file, and a pipe could hang.
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise MetricsError("metrics.json is not a regular file")
    try:
        with path.open("rb") as file:
            raw = file.read(MAX_METRICS_BYTES + 1)
    except FileNotFoundError:
        raise MetricsError("metrics.json is missing") from None
    except OSError as error:
        raise MetricsError(f"metrics.json can't be read: {error.strerror}") from error
    if len(raw) > MAX_METRICS_BYTES:
        raise MetricsError("metrics.json is too large")
    return parse_metrics(raw, metric_name=metric_name, metric_unit=metric_unit)


def parse_metrics(raw: str | bytes, *, metric_name: str, metric_unit: MetricUnit) -> Metrics:
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError) as error:
        raise MetricsError("metrics.json is not valid JSON") from error
    if not isinstance(data, dict):
        raise MetricsError("metrics.json must contain an object")

    if data.get("metric_name") != metric_name:
        raise MetricsError(
            f"metric_name must be {metric_name!r}, got {_short(data.get('metric_name'))}"
        )
    if data.get("metric_unit") != metric_unit.value:
        raise MetricsError(
            f"metric_unit must be {metric_unit.value!r}, got {_short(data.get('metric_unit'))}"
        )

    value = _finite_number(data, "metric_value")
    if metric_unit is MetricUnit.FRACTION and not 0 <= value <= 1:
        raise MetricsError(f"metric_value is a fraction, so it must be 0 to 1, got {value}")
    peak_vram_gb = _finite_number(data, "peak_vram_gb")
    if peak_vram_gb < 0:
        raise MetricsError("peak_vram_gb can't be negative")

    return Metrics(
        metric_name=metric_name,
        metric_value=value,
        metric_unit=metric_unit,
        peak_vram_gb=peak_vram_gb,
    )


def _short(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:60] + "..."


def _finite_number(data: dict[str, Any], key: str) -> float:
    if key not in data:
        raise MetricsError(f"{key} is missing")
    value = data[key]
    # bool is a subclass of int, but `true` is not a measurement.
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise MetricsError(f"{key} must be a number")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise MetricsError(f"{key} must be finite")
    return number
