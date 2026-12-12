"""Run the generic read, prepare, train, and post-processing pipeline."""

import argparse
import json
from pathlib import Path

if __package__:
    from .services.normalization import apply_scalers, fit_scalers
    from .services.post_processing import save_results
    from .services.read_file import read_file
    from .services.set_creation import create_sets
    from .services.training import predict, train_model
else:
    from services.normalization import apply_scalers, fit_scalers
    from services.post_processing import save_results
    from services.read_file import read_file
    from services.set_creation import create_sets
    from services.training import predict, train_model


_DATA_TYPE_EXTENSIONS = {"mf4": ".mf4", "csv": ".csv", "xlsx": ".xlsx"}


def load_config(config_path):
    config_path = Path(config_path).resolve()
    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    if not isinstance(config, dict):
        raise ValueError("The pipeline configuration must be a JSON object.")

    data_type = config.get("DATA_TYPE")
    if not isinstance(data_type, str) or data_type.lower() not in _DATA_TYPE_EXTENSIONS:
        raise ValueError("DATA_TYPE must be one of: mf4, csv, xlsx.")
    config["DATA_TYPE"] = data_type.lower()
    for key in ("inputs", "outputs"):
        columns = config.get(key)
        if (
            not isinstance(columns, list)
            or not columns
            or any(not isinstance(column, str) or not column.strip() for column in columns)
            or len(set(columns)) != len(columns)
        ):
            raise ValueError(f"{key} must be a non-empty list of unique names.")
    if set(config["inputs"]) & set(config["outputs"]):
        raise ValueError("Input and output names must be distinct.")

    base_dir = config_path.parent
    config["config_dir"] = base_dir
    config["data_path"] = (base_dir / config.get("data_path", "data")).resolve()
    config["output_dir"] = (
        base_dir / config.get("output_dir", "training_results")
    ).resolve()
    return config


def find_data_files(config):
    data_path = config["data_path"]
    if data_path.is_file():
        files = [data_path]
    elif data_path.is_dir():
        files = sorted(data_path.glob(config.get("file_pattern", "*")))
    else:
        raise FileNotFoundError(f"Data path does not exist: {data_path}")
    expected_suffix = _DATA_TYPE_EXTENSIONS[config["DATA_TYPE"]]
    files = [
        path
        for path in files
        if path.is_file() and path.suffix.lower() == expected_suffix
    ]
    if not files:
        raise FileNotFoundError(
            f"No {config['DATA_TYPE']} files found at {data_path} "
            f"using pattern {config.get('file_pattern', '*')!r}."
        )
    return files


def run_pipeline(config_path):
    config = load_config(config_path)
    files = find_data_files(config)
    records = [
        read_file(
            path,
            data_type=config["DATA_TYPE"],
            input_columns=config["inputs"],
            target_columns=config["outputs"],
            time_column=config.get("time_column"),
            sample_period_seconds=config.get("sample_period_seconds", 1.0),
            sheet_name=config.get("sheet_name", 0),
        )
        for path in files
    ]
    raw_sets = create_sets(
        records,
        window_steps=config.get("window_steps", 6),
        validation_fraction=config.get("validation_fraction", 0.15),
        test_fraction=config.get("test_fraction", 0.15),
    )
    scalers = fit_scalers(raw_sets["train"])
    scaled_sets = {
        name: apply_scalers(data_set, scalers)
        for name, data_set in raw_sets.items()
    }
    training_config = config.get("training", {})
    if not isinstance(training_config, dict):
        raise ValueError("training must be a JSON object.")

    result = train_model(
        train_set=scaled_sets["train"],
        validation_set=scaled_sets["validation"],
        output_dir=config["output_dir"],
        input_columns=config["inputs"],
        target_columns=config["outputs"],
        scalers=scalers,
        window_steps=config.get("window_steps", 6),
        epochs=training_config.get("epochs", 100),
        patience=training_config.get("patience", 10),
        batch_size=training_config.get("batch_size", 64),
        learning_rate=training_config.get("learning_rate", 0.001),
        hidden_features=training_config.get("hidden_features", 128),
        dense_layer_sizes=tuple(
            training_config.get("dense_layer_sizes", [128, 64])
        ),
        dropout=training_config.get("dropout", 0.1),
        temporal_kernel_size=training_config.get("temporal_kernel_size", 3),
        seed=config.get("seed", 42),
        device_name=training_config.get("device", "auto"),
    )
    test_predictions = predict(
        result["model"],
        scaled_sets["test"],
        result["device"],
        result["batch_size"],
    )
    save_results(
        config["output_dir"],
        result["history"],
        raw_sets["test"],
        test_predictions,
        scalers,
        config["outputs"],
    )
    print(f"Pipeline results saved to: {config['output_dir']}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("config.json"),
        help="Path to the JSON pipeline configuration.",
    )
    args = parser.parse_args(argv)
    run_pipeline(args.config)


if __name__ == "__main__":
    main()
