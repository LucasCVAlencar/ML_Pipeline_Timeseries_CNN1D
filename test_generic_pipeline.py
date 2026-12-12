import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from generic.model import CNN1DSeriesPredictor
from generic.services.normalization import apply_scalers, fit_scalers
from generic.services.read_file import read_file
from generic.services.set_creation import create_sets
from generic.services.training import predict, train_model
from generic.main_pipeline import run_pipeline


class GenericPipelineTests(unittest.TestCase):
    def test_csv_reader_uses_configured_columns_and_time(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "record.csv"
            pd.DataFrame(
                {
                    "seconds": [0, 1, 2],
                    "sensor": [2.0, 3.0, 4.0],
                    "response": [5.0, 6.0, 7.0],
                }
            ).to_csv(path, index=False)

            record = read_file(
                path,
                "csv",
                input_columns=["sensor"],
                target_columns=["response"],
                time_column="seconds",
            )

        np.testing.assert_array_equal(record["times"], [0.0, 1.0, 2.0])
        np.testing.assert_array_equal(record["inputs"].ravel(), [2.0, 3.0, 4.0])
        np.testing.assert_array_equal(record["targets"].ravel(), [5.0, 6.0, 7.0])

    def test_csv_reader_interpolates_to_configured_time_grid(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "record.csv"
            pd.DataFrame(
                {
                    "seconds": [0.0, 0.5, 2.0],
                    "sensor": [0.0, 1.0, 4.0],
                    "response": [0.0, np.nan, 4.0],
                }
            ).to_csv(path, index=False)

            record = read_file(
                path,
                "csv",
                input_columns=["sensor"],
                target_columns=["response"],
                time_column="seconds",
                sample_period_seconds=1.0,
            )

        np.testing.assert_array_equal(record["times"], [0.0, 1.0, 2.0])
        np.testing.assert_allclose(record["inputs"].ravel(), [0.0, 2.0, 4.0])
        np.testing.assert_allclose(record["targets"].ravel(), [0.0, 2.0, 4.0])

    def test_single_recording_is_split_and_normalized_without_nan_targets(self):
        rows = np.arange(60, dtype=np.float64)
        record = {
            "source_file": "record.csv",
            "times": rows,
            "inputs": np.column_stack((rows, rows * 2)),
            "targets": np.column_stack((rows * 3, rows * 4)),
        }
        sets = create_sets([record], window_steps=4)
        scalers = fit_scalers(sets["train"])
        normalized = {
            name: apply_scalers(data_set, scalers)
            for name, data_set in sets.items()
        }

        self.assertEqual(set(normalized), {"train", "validation", "test"})
        self.assertTrue(all(len(item["inputs"]) > 0 for item in normalized.values()))
        self.assertTrue(np.isfinite(normalized["train"]["targets"]).all())
        self.assertLess(
            scalers["input_max"][0],
            sets["test"]["inputs"].max(),
        )

    def test_training_saves_model_and_produces_predictions(self):
        rows = np.arange(60, dtype=np.float64)
        record = {
            "source_file": "record.csv",
            "times": rows,
            "inputs": rows[:, None],
            "targets": (rows * 2)[:, None],
        }
        raw_sets = create_sets([record], window_steps=3)
        scalers = fit_scalers(raw_sets["train"])
        sets = {
            name: apply_scalers(data_set, scalers)
            for name, data_set in raw_sets.items()
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            result = train_model(
                sets["train"],
                sets["validation"],
                output_dir,
                ["input"],
                ["target"],
                scalers,
                window_steps=3,
                epochs=2,
                patience=2,
                batch_size=8,
                hidden_features=8,
                dense_layer_sizes=(8,),
                device_name="cpu",
            )
            predictions = predict(
                result["model"],
                sets["test"],
                result["device"],
                result["batch_size"],
            )

            self.assertTrue((output_dir / "model.pt").is_file())
            self.assertIsInstance(result["model"], CNN1DSeriesPredictor)
            self.assertEqual(predictions.shape, sets["test"]["targets"].shape)
            self.assertTrue(np.isfinite(predictions).all())

    def test_pipeline_runs_from_json_through_post_processing(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data"
            data_dir.mkdir()
            rows = np.arange(60, dtype=np.float64)
            pd.DataFrame(
                {
                    "time_s": rows,
                    "sensor": rows,
                    "response": rows * 2,
                }
            ).to_csv(data_dir / "record.csv", index=False)
            config_path = root / "config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "DATA_TYPE": "csv",
                        "data_path": "data",
                        "file_pattern": "*.csv",
                        "time_column": "time_s",
                        "inputs": ["sensor"],
                        "outputs": ["response"],
                        "output_dir": "results",
                        "window_steps": 3,
                        "training": {
                            "epochs": 1,
                            "patience": 1,
                            "batch_size": 8,
                            "hidden_features": 8,
                            "dense_layer_sizes": [8],
                            "device": "cpu",
                        },
                    }
                ),
                encoding="utf-8",
            )

            run_pipeline(config_path)

            results_dir = root / "results"
            for output_name in (
                "model.pt",
                "training_history.csv",
                "test_predictions.csv",
                "test_metrics.csv",
                "training_loss.png",
                "prediction_scatter.png",
            ):
                self.assertTrue((results_dir / output_name).is_file(), output_name)


if __name__ == "__main__":
    unittest.main()
