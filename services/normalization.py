"""Fit and apply min-max scaling using training data only."""

import numpy as np


def fit_scalers(training_set):
    inputs = training_set["inputs"].reshape(-1, training_set["inputs"].shape[-1])
    input_min = inputs.min(axis=0)
    input_max = inputs.max(axis=0)

    targets = training_set["targets"]
    target_mask = training_set["target_mask"]
    target_min = []
    target_max = []
    for column_index in range(targets.shape[1]):
        valid_values = targets[target_mask[:, column_index], column_index]
        if not len(valid_values):
            raise ValueError(
                f"Training data contains no valid values for output "
                f"column {column_index}."
            )
        target_min.append(valid_values.min())
        target_max.append(valid_values.max())

    return {
        "input_min": input_min,
        "input_max": input_max,
        "target_min": np.asarray(target_min, dtype=np.float64),
        "target_max": np.asarray(target_max, dtype=np.float64),
    }


def apply_scalers(data_set, scalers):
    inputs = _scale(
        data_set["inputs"],
        scalers["input_min"],
        scalers["input_max"],
    )
    targets = _scale(
        data_set["targets"],
        scalers["target_min"],
        scalers["target_max"],
    )
    targets[~data_set["target_mask"]] = 0.0
    return {
        **data_set,
        "inputs": inputs.astype(np.float32),
        "targets": targets.astype(np.float32),
    }


def inverse_scale(values, minimum, maximum):
    return np.asarray(values) * _safe_span(minimum, maximum) + minimum


def _scale(values, minimum, maximum):
    return (np.asarray(values) - minimum) / _safe_span(minimum, maximum)


def _safe_span(minimum, maximum):
    span = np.asarray(maximum, dtype=np.float64) - np.asarray(
        minimum,
        dtype=np.float64,
    )
    return np.where(span < 1e-8, 1.0, span)
