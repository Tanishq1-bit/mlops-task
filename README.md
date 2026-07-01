# MLOps Batch Signal Job

A minimal MLOps-style batch job that computes a rolling mean on OHLCV close prices and generates a binary trading signal. Designed for reproducibility, observability, and deployment readiness.

## What It Does

1. Loads config from `config.yaml` (seed, window, version)
2. Reads `data.csv` (10,000 rows OHLCV data)
3. Computes rolling mean on `close` with configurable window
4. Generates binary signal: `1` if `close > rolling_mean`, else `0`
5. Writes structured `metrics.json` and detailed `run.log`

## Project Structure

```
mlops-task/
├── run.py           # Main batch job
├── config.yaml      # Configuration
├── data.csv         # Input OHLCV dataset (10,000 rows)
├── requirements.txt # Python dependencies
├── Dockerfile       # Docker setup
├── metrics.json     # Sample output from successful run
├── run.log          # Sample log from successful run
└── README.md        # This file
```

## Local Run Instructions

### Prerequisites
- Python 3.9+
- pip

### Setup
```bash
pip install -r requirements.txt
```

### Run
```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

### Expected Output
```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.5002,
  "latency_ms": 19,
  "seed": 42,
  "status": "success"
}
```

## Docker Build & Run

### Build
```bash
docker build -t mlops-task .
```

### Run
```bash
docker run --rm mlops-task
```

The container includes `data.csv` and `config.yaml`, produces `metrics.json` and `run.log`, and prints final metrics JSON to stdout.

- Exit code `0` = success
- Exit code non-zero = failure

## Configuration

`config.yaml` fields:

| Field | Type | Description |
|-------|------|-------------|
| `seed` | int | Random seed for reproducibility |
| `window` | int | Rolling mean window size |
| `version` | str | Job version identifier |

## Signal Logic

- Rolling mean computed on `close` column using `window` from config
- First `window-1` rows have NaN rolling mean and receive `signal=0`
- `signal = 1` if `close > rolling_mean`, else `signal = 0`
- `signal_rate = mean(signal)` across all rows

## Example metrics.json

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.5002,
  "latency_ms": 19,
  "seed": 42,
  "status": "success"
}
```

## Error Handling

The job handles these cases cleanly:
- Missing input file
- Invalid CSV format
- Empty CSV file
- Missing `close` column
- Invalid config structure
- Missing config fields

On error, `metrics.json` is still written:
```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```
