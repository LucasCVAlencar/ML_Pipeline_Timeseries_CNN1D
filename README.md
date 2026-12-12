# Generic training pipeline

Run directly from this folder:

```powershell
python main_pipeline.py --config config.json
```

Install the standalone dependencies from this folder with
`python -m pip install .`. To run it in Docker, build the image from this
folder and mount the input and result folders:

```powershell
docker build -t generic-training .
docker run --rm `
  -v "${PWD}\data:/app/data" `
  -v "${PWD}\training_results:/app/training_results" `
  generic-training
```

Edit `config.json` to select `DATA_TYPE` (`mf4`, `csv`, or `xlsx`), data
location, input/output names, and training settings. For CSV and XLSX, names
must match column headers; `time_column` is optional and timestamps are
generated from row numbers when it is omitted. For MF4, names must match
scalar signal names. All formats are interpolated onto a common time grid
using `sample_period_seconds` (default: one second); set it to the desired
sampling interval in the same time units as `time_column`. Interpolation
fills gaps between finite measurements and does not extrapolate beyond the
shared time range of the configured signals. Data and output paths are
relative to the configuration file. `file_pattern` selects input files when
`data_path` is a directory.

## Example data

The `pipeline_test` folder contains `example_csv.csv` and `example_xlsx.xlsx`,
each with 1,000 sample rows and the same columns:

- `Date`: human-readable timestamp; included as reference, not used by default.
- `Rel. Time`: irregularly spaced time values used for interpolation.
- `Measurement_Input`: example input signal.
- `Measurement_Output`: example target signal.

To try the CSV example, set these values in `config.json`:

```json
{
  "DATA_TYPE": "csv",
  "data_path": "pipeline_test",
  "file_pattern": "example_csv.csv",
  "time_column": "Rel. Time",
  "inputs": ["Measurement_Input"],
  "outputs": ["Measurement_Output"],
  "sample_period_seconds": 1.0
}
```

Run `python main_pipeline.py --config config.json` from this folder. To use the
XLSX example instead, change `DATA_TYPE` to `xlsx` and `file_pattern` to
`example_xlsx.xlsx`; keep the column names the same.

The pipeline splits every recording chronologically into train, validation,
and test sections. Set each section long enough to contain at least
`window_steps` rows. The configuration's input and output names are lists of
columns/signals, so the same pipeline can be reused without editing Python
code. Training uses the repository's existing `CNN1DSeriesPredictor`, with
its convolution width, dense layers, dropout, and temporal kernel configurable
under `training`.

The output directory contains the best model checkpoint, training history,
test predictions and metrics, and training-loss and prediction-scatter plots.
