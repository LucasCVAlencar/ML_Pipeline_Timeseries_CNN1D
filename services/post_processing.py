"""Save training history, test predictions, metrics, and plots."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .normalization import inverse_scale


def save_results(output_dir, history, test_set, predictions, scalers, target_columns):
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    actual = inverse_scale(
        test_set["targets"],
        scalers["target_min"],
        scalers["target_max"],
    )
    predicted = inverse_scale(
        predictions,
        scalers["target_min"],
        scalers["target_max"],
    )
    valid_mask = np.asarray(test_set["target_mask"], dtype=bool)

    prediction_rows = []
    metric_rows = []
    for column_index, column_name in enumerate(target_columns):
        valid = valid_mask[:, column_index]
        errors = predicted[valid, column_index] - actual[valid, column_index]
        rmse = float(np.sqrt(np.mean(np.square(errors)))) if len(errors) else np.nan
        mae = float(np.mean(np.abs(errors))) if len(errors) else np.nan
        metric_rows.append(
            {
                "target": column_name,
                "rmse": rmse,
                "mae": mae,
                "points": int(valid.sum()),
            }
        )
        for index in np.flatnonzero(valid):
            prediction_rows.append(
                {
                    "source_file": test_set["source_files"][index],
                    "time": test_set["times"][index],
                    "target": column_name,
                    "actual": actual[index, column_index],
                    "predicted": predicted[index, column_index],
                }
            )

    pd.DataFrame(prediction_rows).to_csv(
        output_dir / "test_predictions.csv",
        index=False,
    )
    pd.DataFrame(metric_rows).to_csv(output_dir / "test_metrics.csv", index=False)
    _save_plots(output_dir, history, actual, predicted, valid_mask, target_columns)


def _save_plots(output_dir, history, actual, predicted, target_mask, target_columns):
    history_frame = pd.DataFrame(history)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(history_frame["epoch"], history_frame["train_loss"], label="Train")
    axis.plot(
        history_frame["epoch"],
        history_frame["validation_loss"],
        label="Validation",
    )
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Normalized MSE")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "training_loss.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(
        len(target_columns),
        1,
        figsize=(8, max(4, len(target_columns) * 3.8)),
        squeeze=False,
    )
    for index, target in enumerate(target_columns):
        axis = axes[index, 0]
        valid = target_mask[:, index]
        axis.set_title(str(target))
        axis.set_xlabel("Actual")
        axis.set_ylabel("Predicted")
        axis.grid(True, alpha=0.3)
        if not valid.any():
            axis.text(
                0.5,
                0.5,
                "No valid test outputs",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
            continue
        axis.scatter(
            actual[valid, index],
            predicted[valid, index],
            s=8,
            alpha=0.45,
            edgecolors="none",
        )
        lower = min(actual[valid, index].min(), predicted[valid, index].min())
        upper = max(actual[valid, index].max(), predicted[valid, index].max())
        axis.plot([lower, upper], [lower, upper], "--", color="black", linewidth=1)
    figure.tight_layout()
    figure.savefig(output_dir / "prediction_scatter.png", dpi=150)
    plt.close(figure)
