"""
MLOps-style batch job for computing rolling mean signal on OHLCV data.
Usage: python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_job")
    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )
    # File handler
    fh = logging.FileHandler(log_file, mode="w")
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    return logger


def write_metrics(output_path: str, payload: dict):
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)


def load_config(config_path: str, logger: logging.Logger) -> dict:
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    if config is None:
        raise ValueError("Config file is empty or invalid YAML.")
    required_fields = ["seed", "window", "version"]
    missing = [field for field in required_fields if field not in config]
    if missing:
        raise ValueError(f"Missing required config fields: {missing}")
    if not isinstance(config["seed"], int):
        raise ValueError(f"'seed' must be an integer, got: {type(config['seed'])}")
    if not isinstance(config["window"], int) or config["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got: {config['window']}")
    if not isinstance(config["version"], str):
        raise ValueError(f"'version' must be a string, got: {type(config['version'])}")
    logger.info(f"Config loaded and validated: seed={config['seed']}, window={config['window']}, version={config['version']}")
    return config


def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    if not Path(input_path).exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        raise ValueError(f"Invalid CSV format: {e}")
    if df.empty:
        raise ValueError("Input CSV is empty.")
    if "close" not in df.columns:
        raise ValueError(f"Missing required column 'close'. Found columns: {list(df.columns)}")
    logger.info(f"Dataset loaded: {len(df)} rows, columns: {list(df.columns)}")
    return df


def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.DataFrame:
    """
    Compute rolling mean on 'close' column.
    First (window-1) rows will have NaN rolling_mean and are excluded from signal computation.
    """
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window, min_periods=window).mean()
    nan_count = df["rolling_mean"].isna().sum()
    logger.info(f"Rolling mean computed with window={window}. First {nan_count} rows have NaN (excluded from signal).")
    return df


def compute_signal(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """
    signal = 1 if close > rolling_mean, else 0.
    Rows where rolling_mean is NaN are assigned signal = 0.
    """
    df = df.copy()
    df["signal"] = np.where(
        df["rolling_mean"].notna() & (df["close"] > df["rolling_mean"]),
        1, 0
    )
    signal_count = df["signal"].sum()
    logger.info(f"Signal generated: {signal_count} rows with signal=1 out of {len(df)} total rows.")
    return df


def main():
    parser = argparse.ArgumentParser(description="MLOps batch signal job")
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--output", required=True, help="Path to output metrics JSON file")
    parser.add_argument("--log-file", required=True, help="Path to log file")
    args = parser.parse_args()

    logger = setup_logging(args.log_file)
    logger.info("=" * 60)
    logger.info("MLOps Batch Job Starting")
    logger.info(f"Input: {args.input} | Config: {args.config} | Output: {args.output} | Log: {args.log_file}")
    logger.info("=" * 60)

    start_time = time.time()
    version = "v1"  # fallback before config loaded

    try:
        # Step 1: Load and validate config
        logger.info("Step 1: Loading and validating config...")
        config = load_config(args.config, logger)
        version = config["version"]
        seed = config["seed"]
        window = config["window"]

        # Set seed for reproducibility
        np.random.seed(seed)
        logger.info(f"Random seed set: {seed}")

        # Step 2: Load and validate dataset
        logger.info("Step 2: Loading and validating dataset...")
        df = load_dataset(args.input, logger)
        rows_loaded = len(df)

        # Step 3: Compute rolling mean
        logger.info(f"Step 3: Computing rolling mean with window={window}...")
        df = compute_rolling_mean(df, window, logger)

        # Step 4: Generate signal
        logger.info("Step 4: Generating binary signal (close > rolling_mean)...")
        df = compute_signal(df, logger)

        # Step 5: Compute metrics
        logger.info("Step 5: Computing metrics...")
        latency_ms = round((time.time() - start_time) * 1000)
        rows_processed = rows_loaded
        signal_rate = round(float(df["signal"].mean()), 4)

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success"
        }

        write_metrics(args.output, metrics)
        logger.info(f"Metrics: rows_processed={rows_processed}, signal_rate={signal_rate}, latency_ms={latency_ms}ms")
        logger.info("=" * 60)
        logger.info("Job completed successfully.")
        logger.info("=" * 60)

        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as e:
        latency_ms = round((time.time() - start_time) * 1000)
        logger.error(f"Job failed: {e}", exc_info=True)
        error_metrics = {
            "version": version,
            "status": "error",
            "error_message": str(e)
        }
        write_metrics(args.output, error_metrics)
        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
