"""Create chronological train, validation, and test sets."""

import numpy as np


def create_sets(
    records,
    window_steps,
    validation_fraction=0.15,
    test_fraction=0.15,
):
    if window_steps <= 0:
        raise ValueError("window_steps must be a positive integer.")
    if (
        validation_fraction <= 0
        or test_fraction <= 0
        or validation_fraction + test_fraction >= 1
    ):
        raise ValueError(
            "Validation and test fractions must be positive and sum to less than 1."
        )
    if not records:
        raise ValueError("At least one input recording is required.")

    sets = {
        name: {
            "inputs": [],
            "targets": [],
            "target_mask": [],
            "times": [],
            "source_files": [],
        }
        for name in ("train", "validation", "test")
    }
    for record in records:
        inputs = record["inputs"]
        targets = record["targets"]
        times = record["times"]
        if len(inputs) != len(targets) or len(inputs) != len(times):
            raise ValueError(
                f"Input, output, and timestamp lengths differ for "
                f"{record['source_file']}."
            )

        row_count = len(inputs)
        train_end = int(row_count * (1 - validation_fraction - test_fraction))
        validation_end = int(row_count * (1 - test_fraction))
        boundaries = {
            "train": (0, train_end),
            "validation": (train_end, validation_end),
            "test": (validation_end, row_count),
        }
        for split_name, (start, end) in boundaries.items():
            if end - start < window_steps:
                raise ValueError(
                    f"{record['source_file']} has fewer than {window_steps} "
                    f"rows in its {split_name} split."
                )
            split_inputs = inputs[start:end]
            split_targets = targets[start:end]
            split_times = times[start:end]
            windows = np.stack(
                [
                    split_inputs[index : index + window_steps]
                    for index in range(len(split_inputs) - window_steps + 1)
                ]
            )
            endpoint_targets = split_targets[window_steps - 1 :]
            endpoint_times = split_times[window_steps - 1 :]
            target_mask = np.isfinite(endpoint_targets)
            sets[split_name]["inputs"].append(windows)
            sets[split_name]["targets"].append(
                np.nan_to_num(endpoint_targets, nan=0.0)
            )
            sets[split_name]["target_mask"].append(target_mask)
            sets[split_name]["times"].append(endpoint_times)
            sets[split_name]["source_files"].extend(
                [record["source_file"]] * len(endpoint_times)
            )

    for split_name, data_set in sets.items():
        for key in ("inputs", "targets", "target_mask", "times"):
            data_set[key] = np.concatenate(data_set[key], axis=0)
        data_set["source_files"] = np.asarray(data_set["source_files"])
        if not data_set["target_mask"].any():
            raise ValueError(f"The {split_name} split contains no valid outputs.")
    return sets
