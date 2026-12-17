"""Run a quick, reproducible health check of the project's prediction workflow.

Run from the project root:
    python scripts/check_prediction.py

This checks exported model artifacts and runs a historical t+1h inference on the
latest usable row in the bundled NOAA dataset. It does NOT claim to forecast
current weather. Use the dashboard's experimental Open-Meteo mode for a
current-input demonstration, with the documented domain-shift caveat.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

from thunderstorm.config import PRIMARY_DATASET, TIMESTAMP  # noqa: E402
from thunderstorm.data_loader import load_weather_csv  # noqa: E402
from thunderstorm.future.predict import (  # noqa: E402
    DEFAULT_MODELS, PredictionInputError, load_all_exported_models, predict_next_hour,
)
from predict_helpers import build_dataset_history_window  # noqa: E402


def main() -> int:
    print("THUNDERSTORM PREDICTION DIAGNOSTICS")
    print("=" * 42)
    print(f"Project: {ROOT}")
    print(f"Dataset: {PRIMARY_DATASET}")
    if not PRIMARY_DATASET.exists():
        print("FAIL: primary dataset is missing.")
        return 2

    try:
        loaded = load_all_exported_models(DEFAULT_MODELS, ROOT / "models")
        print(f"PASS: loaded {len(loaded)} exported model pipelines: {', '.join(loaded)}")
    except Exception as exc:
        print(f"FAIL: model loading error ({type(exc).__name__}): {exc}")
        print("Check requirements.txt and the models/ directory.")
        return 3

    try:
        frame, info = load_weather_csv(str(PRIMARY_DATASET))
        frame = frame.sort_values(TIMESTAMP).reset_index(drop=True)
        print(f"PASS: loaded {len(frame):,} weather rows")
        print(f"Date range: {frame[TIMESTAMP].min()} to {frame[TIMESTAMP].max()}")
        print(f"Source: {info.get('data_source', 'unknown')}")
    except Exception as exc:
        print(f"FAIL: dataset loading error ({type(exc).__name__}): {exc}")
        return 4

    # Search backward for a valid contiguous issue-hour window, rather than
    # assuming the last timestamp is usable.
    last_error = None
    for issue_hour in reversed(frame[TIMESTAMP].dropna().dt.floor("h").drop_duplicates().tolist()):
        try:
            window, actual = build_dataset_history_window(frame, issue_hour, lookback_hours=192)
            result = predict_next_hour(
                window, issue_time=issue_hour, models_dir=ROOT / "models",
                include_shap=False,
            )
            print(f"PASS: historical t+1h prediction ran at issue time {result['issue_time']}")
            print(f"Target hour: {result['predicted_target_hour']}")
            print(f"Actual target available in dataset: {actual['observed']}")
            for name, output in result["models"].items():
                print(f"  {name}: probability={output['probability']:.4f}")
            print("\nIMPORTANT: This is a historical backtest, not a forecast for today's weather.")
            print("For current-input testing, open Streamlit > Predict > Open-Meteo experimental mode.")
            return 0
        except (PredictionInputError, ValueError, KeyError) as exc:
            last_error = exc
            continue
        except Exception as exc:
            print(f"FAIL: prediction runtime error ({type(exc).__name__}): {exc}")
            return 5

    print(f"FAIL: no usable historical issue hour found. Last validation error: {last_error}")
    return 6


if __name__ == "__main__":
    raise SystemExit(main())
