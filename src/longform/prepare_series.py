from __future__ import annotations

import math
from array import array
from dataclasses import dataclass
from typing import Any

import torch

from src.common.timeparse import iso_to_seconds, normalize_iso
from src.modeling.lstm_autoencoder import create_sliding_windows

# Long-form input for the autoencoder: windows of consecutive readings of ONE series, read from
# `samples`. Each step is (z-scored value, scaled log time since the previous reading). A categorical
# (STATUS) series has no number: its step is (0, time since previous, one-hot of its state), like the
# wide `prepare` one-hot encoding. Training pads the one-hot part to the widest series.
# Window size, stride and the training settings come from the usual training config.

FEATURE_COLUMNS = ["value", "time_since_previous"]


@dataclass(frozen=True)
class LongFormConfig:
    value: str = "eu_else_dn"  # eu_else_dn | dn | eu
    series: list[str] | None = None
    start: str | None = None
    end: str | None = None
    max_gap_seconds: float = 3600.0
    normalize_fraction: float = 0.2
    max_windows_per_series: int = 500
    max_abs_value: float = 1e9  # readings with a larger magnitude are treated as corrupt and dropped


@dataclass
class SeriesReadings:
    series_id: int
    key: str
    ts: list[str]
    seconds: list[float]
    values: array  # numeric: the readings. categorical: index into `categories`.
    categories: list[str] | None = None


def select_series(conn, dataset_id: int, config: LongFormConfig) -> list[tuple[int, str, str]]:
    rows = conn.execute(
        "SELECT series_id, series_key, kind FROM series_catalog WHERE dataset_id = ? ORDER BY series_id",
        (dataset_id,),
    ).fetchall()
    if config.series is not None:
        missing = sorted(set(config.series) - {r["series_key"] for r in rows})
        if missing:
            raise ValueError(f"Series not in the catalog for dataset {dataset_id}: {missing[:10]}")
        rows = [r for r in rows if r["series_key"] in config.series]
    if not rows:
        raise ValueError(f"No series for dataset {dataset_id}.")
    return [(r["series_id"], r["series_key"], r["kind"]) for r in rows]


def load_readings(
    conn, dataset_id: int, series_id: int, key: str, config: LongFormConfig, kind: str = "numeric"
) -> SeriesReadings | None:
    """One series in time order: same-time duplicates keep the last reading, non-finite and corrupt
    (|value| > config.max_abs_value) values dropped."""
    sql = "SELECT ts, value_eu, value_dn, status FROM samples WHERE dataset_id = ? AND series_id = ?"
    params: list[Any] = [dataset_id, series_id]
    if config.start:
        sql += " AND ts >= ?"
        params.append(normalize_iso(config.start))
    if config.end:
        sql += " AND ts <= ?"
        params.append(normalize_iso(config.end))
    rows = conn.execute(sql + " ORDER BY ts, sample_id", params).fetchall()
    if kind == "categorical":
        return _status_readings(rows, series_id, key, config)

    use_eu = config.value == "eu" or (
        config.value == "eu_else_dn" and rows and all(r["value_eu"] is not None for r in rows)
    )
    column = "value_eu" if use_eu else "value_dn"
    last: dict[str, float] = {}
    for row in rows:
        if row[column] is not None and math.isfinite(row[column]) and abs(row[column]) <= config.max_abs_value:
            last[row["ts"]] = row[column]
    if not last:
        return None
    ts = list(last)
    return SeriesReadings(series_id, key, ts, [iso_to_seconds(t) for t in ts], array("d", last.values()))


def _status_readings(rows, series_id: int, key: str, config: LongFormConfig) -> SeriesReadings | None:
    last = {r["ts"]: r["status"] for r in rows if r["status"] is not None}  # last reading per time wins
    if not last:
        return None
    categories = sorted(set(last.values()))
    index = {state: i for i, state in enumerate(categories)}
    ts = list(last)
    return SeriesReadings(
        series_id, key, ts, [iso_to_seconds(t) for t in ts], array("d", [index[s] for s in last.values()]), categories
    )


def fit_normalization(readings: SeriesReadings, fraction: float) -> tuple[float, float]:
    head = readings.values[: max(2, math.ceil(fraction * len(readings.values)))]
    mean = sum(head) / len(head)
    std = math.sqrt(sum((v - mean) ** 2 for v in head) / len(head))
    return mean, (std if std > 0 else 1.0)


def build_windows(
    readings: SeriesReadings, mean: float, std: float, config: LongFormConfig, window_size: int, stride: int
) -> torch.Tensor | None:
    """Sliding windows over each gap-free run of readings, so a window never crosses a long gap."""
    scale = math.log1p(config.max_gap_seconds)
    steps, runs, run_start = [], [], 0
    for i, value in enumerate(readings.values):
        dt = readings.seconds[i] - readings.seconds[i - 1] if i else 0.0
        if dt > config.max_gap_seconds:
            runs.append((run_start, i))
            run_start = i
        dt_feature = math.log1p(min(dt, config.max_gap_seconds)) / scale
        if readings.categories is None:
            steps.append([(value - mean) / std, dt_feature])
        else:
            steps.append([0.0, dt_feature] + [1.0 if j == int(value) else 0.0 for j in range(len(readings.categories))])
    runs.append((run_start, len(steps)))

    data = torch.tensor(steps, dtype=torch.float32)
    windows = [create_sliding_windows(data[a:b], window_size, stride) for a, b in runs]
    windows = torch.cat([w for w in windows if w.size(0)]) if any(w.size(0) for w in windows) else None
    if windows is not None:
        windows[:, 0, 1] = 0.0  # the first step of a window has no predecessor inside it
    return windows


def pad_features(windows: torch.Tensor, width: int) -> torch.Tensor:
    """Zero-pad the feature axis, so series with fewer states fit the widest one."""
    return torch.nn.functional.pad(windows, (0, width - windows.size(2)))


