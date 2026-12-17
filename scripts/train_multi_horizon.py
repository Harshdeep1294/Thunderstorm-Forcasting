"""Train and evaluate separate 1h, 3h and 6h thunderstorm models.

This is an experimental research pipeline. It preserves the existing Model v2
artifacts and writes new models/reports under models/multi_horizon/ and
reports/multi_horizon/.

Run from the repository root:
    python scripts/train_multi_horizon.py
    python scripts/train_multi_horizon.py --models random_forest logistic_regression

The default chronological split is 2020-2023 train, 2024 validation, and
2025-2026 test. Thresholds are selected on validation only; test data is used
only for final evaluation. The target is a source-coded thunderstorm candidate,
not independently verified ground truth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thunderstorm.analysis import hourly_regular  # noqa: E402
from thunderstorm.config import PRIMARY_DATASET  # noqa: E402
from thunderstorm.data_loader import load_weather_csv  # noqa: E402
from thunderstorm.future.evaluation import (  # noqa: E402
    calendar_year_split,
    evaluate_events,
    hourly_classification_metrics,
    persistence_predictions,
)
from thunderstorm.future.features import (  # noqa: E402
    add_cyclical_time_features,
    add_issue_time_thunder_features,
    add_lag_and_trend_features,
    assert_no_target_leakage,
    assert_regular_hourly_index,
)
from thunderstorm.future.models import get_models  # noqa: E402
from thunderstorm.future.targets import HORIZONS_HOURS, make_horizon_target, target_summary  # noqa: E402

BASE_COLS = [
    "temperature_c", "dew_point_c", "humidity_pct", "pressure_hpa",
    "wind_speed_kmh", "wind_direction_deg",
]
LAGS = (1, 3, 6)
CAP_HOURS = 168
GAP_HOURS = 6


def select_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select an F1-maximising threshold using validation data only."""
    from sklearn.metrics import precision_recall_curve

    if len(np.unique(y_true)) < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(thresholds[int(np.argmax(f1))])


def _build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    available = [c for c in BASE_COLS if c in df.columns]
    missing = sorted(set(BASE_COLS) - set(available))
    if missing:
        raise ValueError(f"Primary dataset is missing required weather fields: {missing}")

    hourly = hourly_regular(df, available)
    thunder = hourly["thunder"]
    feature_frame = hourly[available].reset_index()
    feature_frame.columns = ["timestamp"] + available
    assert_regular_hourly_index(feature_frame, ts_col="timestamp")
    feature_frame = add_lag_and_trend_features(feature_frame, available, lags=LAGS)
    feature_frame = add_cyclical_time_features(feature_frame, ts_col="timestamp")
    feature_frame = add_issue_time_thunder_features(
        feature_frame, thunder, ts_col="timestamp", cap_hours=CAP_HOURS
    )
    feature_cols = [c for c in feature_frame.columns if c != "timestamp"]
    assert_no_target_leakage(feature_cols, allow_issue_time_thunder=True)
    return feature_frame.set_index("timestamp"), thunder


def run_experiment(dataset: Path, horizons: list[int], model_names: list[str]) -> dict:
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    import joblib

    raw, load_info = load_weather_csv(str(dataset))
    features, thunder = _build_features(raw)
    model_dir = ROOT / "models" / "multi_horizon"
    report_dir = ROOT / "reports" / "multi_horizon"
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    dataset_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()
    results: list[dict] = []
    all_predictions: list[pd.DataFrame] = []
    for horizon in horizons:
        target_name = f"thunder_next_{horizon}h"
        target = make_horizon_target(thunder, horizon)
        joined = features.copy()
        joined[target_name] = target
        # Keep the target's unknown rows excluded; imputation is fitted only
        # on training data after the chronological split.
        joined = joined.reset_index().rename(columns={"index": "timestamp"})
        # Require an observed issue-hour thunder state so the persistence
        # baseline is evaluated on exactly the same rows as the ML models.
        # Other meteorological feature gaps are handled by train-only imputation.
        joined = joined.dropna(subset=[target_name, "thunder_now"])
        train, val, test = calendar_year_split(
            joined, ts_col="timestamp", gap_hours=max(GAP_HOURS, horizon)
        )
        if train.empty or val.empty or test.empty:
            raise ValueError(
                f"Horizon {horizon}h produced an empty split: "
                f"train={len(train)}, validation={len(val)}, test={len(test)}."
            )
        feature_cols = [c for c in features.columns if c in joined.columns]
        X_train, y_train = train[feature_cols], train[target_name].astype(int).to_numpy()
        X_val, y_val = val[feature_cols], val[target_name].astype(int).to_numpy()
        X_test, y_test = test[feature_cols], test[target_name].astype(int).to_numpy()
        if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2:
            raise ValueError(f"Horizon {horizon}h needs both classes in train and validation.")

        imbalance = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
        estimators = get_models(imbalance_ratio=imbalance)
        missing_models = sorted(set(model_names) - set(estimators))
        if missing_models:
            raise ValueError(f"Requested model(s) unavailable in this environment: {missing_models}")

        # Simple imputer is learned on train only and is bundled with the model.
        for model_name in model_names:
            estimator = estimators[model_name]
            pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="mean")),
                ("estimator", estimator),
            ])
            pipeline.fit(X_train, y_train)
            val_prob = pipeline.predict_proba(X_val)[:, 1]
            threshold = select_f1_threshold(y_val, val_prob)
            test_prob = pipeline.predict_proba(X_test)[:, 1]
            test_pred = (test_prob >= threshold).astype(int)
            metrics = hourly_classification_metrics(y_test, test_pred, test_prob)
            event_metrics = evaluate_events(
                pd.DatetimeIndex(test["timestamp"]), y_test, test_pred,
                horizon_h=horizon, quiet_hours=3,
            )
            model_key = f"{horizon}h_{model_name}"
            joblib_path = model_dir / f"{model_key}.joblib"
            joblib.dump(pipeline, joblib_path)
            metadata = {
                "experiment": "multi_horizon_v1",
                "horizon_hours": horizon,
                "target": target_name,
                "model_name": model_name,
                "features": feature_cols,
                "threshold_validation_max_f1": threshold,
                "train_years": [2020, 2021, 2022, 2023],
                "validation_years": [2024],
                "test_years": [2025, 2026],
                "dataset_path": str(dataset.relative_to(ROOT)),
                "dataset_sha256": dataset_hash,
                "target_definition": "At least one source-coded thunderstorm hour in T+1 through T+h; unknown future hours excluded.",
                "label_caveat": "Candidate labels from source weather codes; not independently validated ground truth.",
            }
            (model_dir / f"{model_key}_metadata.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )
            results.append({
                "horizon_hours": horizon,
                "model": model_name,
                "threshold_selected_on_validation": round(float(threshold), 6),
                **metrics,
                "event_metrics": event_metrics,
                "train_rows": len(train), "validation_rows": len(val), "test_rows": len(test),
                "train_positives": int(y_train.sum()),
                "validation_positives": int(y_val.sum()),
                "test_positives": int(y_test.sum()),
                "model_artifact": str(joblib_path.relative_to(ROOT)),
            })
            all_predictions.append(pd.DataFrame({
                "timestamp": pd.to_datetime(test["timestamp"]).to_numpy(),
                "horizon_hours": horizon,
                "model": model_name,
                "y_true": y_test,
                "probability": test_prob,
                "threshold": threshold,
                "y_pred": test_pred,
            }))

        # Transparent baseline: current-hour thunder state carried forward.
        origins = pd.DatetimeIndex(test["timestamp"])
        persistence = persistence_predictions(thunder, origins, allow_nan=False)
        baseline_metrics = hourly_classification_metrics(y_test, persistence)
        baseline_events = evaluate_events(
            origins, y_test, persistence, horizon_h=horizon, quiet_hours=3
        )
        results.append({
            "horizon_hours": horizon,
            "model": "persistence_current_hour",
            "threshold_selected_on_validation": None,
            **baseline_metrics,
            "event_metrics": baseline_events,
            "train_rows": len(train), "validation_rows": len(val), "test_rows": len(test),
            "train_positives": int(y_train.sum()),
            "validation_positives": int(y_val.sum()),
            "test_positives": int(y_test.sum()),
            "model_artifact": None,
        })
        all_predictions.append(pd.DataFrame({
            "timestamp": origins.to_numpy(), "horizon_hours": horizon,
            "model": "persistence_current_hour", "y_true": y_test,
            "probability": np.nan, "threshold": np.nan, "y_pred": persistence,
        }))

        print(f"Completed {horizon}h target: train={len(train):,}, val={len(val):,}, test={len(test):,}")
        print(f"  Target summary: {target_summary(target)}")

    summary = {
        "experiment": "multi_horizon_v1",
        "dataset": str(dataset.relative_to(ROOT)),
        "dataset_sha256": dataset_hash,
        "data_load_info": load_info,
        "horizons_hours": horizons,
        "models": model_names,
        "split": {"train": "2020-2023", "validation": "2024", "test": "2025-2026", "gap_hours": GAP_HOURS},
        "results": results,
        "caveat": "Thunderstorm labels are source-coded candidates, not independently validated ground truth. Results are experimental and not operational forecasts.",
    }
    (report_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    pd.DataFrame([{k: v for k, v in row.items() if k != "event_metrics"} for row in results]).to_csv(
        report_dir / "metrics.csv", index=False
    )
    pd.concat(all_predictions, ignore_index=True).to_csv(report_dir / "test_predictions.csv", index=False)
    print(f"Saved results to {report_dir.relative_to(ROOT)}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(PRIMARY_DATASET), help="Input hourly weather CSV")
    parser.add_argument("--horizons", nargs="+", type=int, choices=HORIZONS_HOURS, default=list(HORIZONS_HOURS))
    parser.add_argument(
        "--models", nargs="+", choices=["logistic_regression", "random_forest", "svm_linear", "xgboost"],
        default=["logistic_regression", "random_forest", "svm_linear", "xgboost"],
    )
    args = parser.parse_args()
    dataset = Path(args.dataset)
    if not dataset.is_absolute():
        dataset = ROOT / dataset
    if not dataset.exists():
        raise SystemExit(f"Dataset not found: {dataset}")
    run_experiment(dataset, args.horizons, args.models)


if __name__ == "__main__":
    main()
