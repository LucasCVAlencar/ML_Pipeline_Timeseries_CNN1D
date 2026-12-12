"""Read configured signals or columns from supported data formats."""

from pathlib import Path

import numpy as np
import pandas as pd


_SUPPORTED_DATA_TYPES = {"mf4", "csv", "xlsx"}


def read_file(
    path,
    data_type,
    input_columns,
    target_columns,
    time_column=None,
    sample_period_seconds=1.0,
    sheet_name=0,
):
    """Return one recording as numeric inputs, targets, and timestamps."""
    path = Path(path)
    data_type = data_type.lower()
    if data_type not in _SUPPORTED_DATA_TYPES:
        raise ValueError(
            f"Unsupported DATA_TYPE {data_type!r}; expected mf4, csv, or xlsx."
        )
    expected_suffix = {"mf4": ".mf4", "csv": ".csv", "xlsx": ".xlsx"}[data_type]
    if path.suffix.lower() != expected_suffix:
        raise ValueError(
            f"{path.name} does not match DATA_TYPE {data_type!r}."
        )
    if not input_columns or not target_columns:
        raise ValueError("At least one input and one output column are required.")
    if not np.isfinite(sample_period_seconds) or sample_period_seconds <= 0:
        raise ValueError("sample_period_seconds must be finite and positive.")

    if data_type == "mf4":
        times, values = _read_mf4(
            path,
            [*input_columns, *target_columns],
            sample_period_seconds,
        )
    else:
        if data_type == "csv":
            frame = pd.read_csv(path)
        else:
            frame = pd.read_excel(path, sheet_name=sheet_name)
        required_columns = [*input_columns, *target_columns]
        if time_column is not None:
            required_columns.append(time_column)
        missing = sorted(set(required_columns) - set(frame.columns))
        if missing:
            raise ValueError(f"{path.name} is missing columns: {missing}")
        if time_column is None:
            times = np.arange(len(frame), dtype=np.float64)
        else:
            times = pd.to_numeric(frame[time_column], errors="coerce").to_numpy(
                dtype=np.float64
            )
        if len(times) == 0:
            raise ValueError(f"{path.name} contains no data rows.")
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError(
                f"{path.name} timestamps must be finite and strictly increasing."
            )
        values = pd.concat(
            [
                frame[input_columns].apply(pd.to_numeric, errors="coerce"),
                frame[target_columns].apply(pd.to_numeric, errors="coerce"),
            ],
            axis=1,
        ).to_numpy(dtype=np.float64)
        times, values = _interpolate_signals(
            path,
            [*input_columns, *target_columns],
            {name: (times, values[:, index]) for index, name in enumerate(
                [*input_columns, *target_columns]
            )},
            sample_period_seconds,
        )

    return {
        "source_file": str(path),
        "times": times,
        "inputs": values[:, : len(input_columns)],
        "targets": values[:, len(input_columns) :],
    }


def _read_mf4(path, channel_names, sample_period_seconds):
    from asammdf import MDF

    mdf = MDF(path)
    try:
        available_channels = set(mdf.channels_db.keys())
        missing = sorted(set(channel_names) - available_channels)
        if missing:
            raise ValueError(f"{path.name} is missing MF4 signals: {missing}")

        signals = {}
        for channel_name in channel_names:
            signal = mdf.get(channel_name)
            timestamps = np.asarray(signal.timestamps, dtype=np.float64)
            samples = np.asarray(signal.samples, dtype=np.float64)
            if samples.ndim != 1 or len(timestamps) != len(samples):
                raise ValueError(
                    f"MF4 signal {channel_name!r} must contain scalar samples."
                )
            signals[channel_name] = (timestamps, samples)
        return _interpolate_signals(
            path,
            channel_names,
            signals,
            sample_period_seconds,
        )
    finally:
        mdf.close()


def _interpolate_signals(path, channel_names, signals, sample_period_seconds):
    cleaned_signals = {}
    for channel_name in channel_names:
        timestamps, samples = signals[channel_name]
        timestamps = np.asarray(timestamps, dtype=np.float64)
        samples = np.asarray(samples, dtype=np.float64)
        if timestamps.ndim != 1 or samples.ndim != 1:
            raise ValueError(f"Signal {channel_name!r} must contain scalar values.")
        if len(timestamps) != len(samples):
            raise ValueError(
                f"Signal {channel_name!r} has mismatched timestamps and values."
            )
        valid = np.isfinite(timestamps) & np.isfinite(samples)
        timestamps, samples = timestamps[valid], samples[valid]
        if len(timestamps) < 2:
            raise ValueError(
                f"Signal {channel_name!r} in {path.name} needs at least "
                "two finite samples for interpolation."
            )
        order = np.argsort(timestamps, kind="stable")
        timestamps, samples = timestamps[order], samples[order]
        unique_timestamps, unique_indices = np.unique(
            timestamps,
            return_index=True,
        )
        timestamps, samples = unique_timestamps, samples[unique_indices]
        if len(timestamps) < 2:
            raise ValueError(
                f"Signal {channel_name!r} in {path.name} needs at least "
                "two distinct timestamps for interpolation."
            )
        cleaned_signals[channel_name] = (timestamps, samples)

    start = max(times[0] for times, _ in cleaned_signals.values())
    end = min(times[-1] for times, _ in cleaned_signals.values())
    if end < start:
        raise ValueError(f"Signals in {path.name} have no common time range.")
    times = np.arange(
        start,
        end + sample_period_seconds * 0.5,
        sample_period_seconds,
        dtype=np.float64,
    )
    if not len(times):
        raise ValueError(f"Signals in {path.name} do not cover a common time grid.")
    values = np.column_stack(
        [
            np.interp(times, signal_times, samples)
            for signal_times, samples in (
                cleaned_signals[name] for name in channel_names
            )
        ]
    )
    return times, values
