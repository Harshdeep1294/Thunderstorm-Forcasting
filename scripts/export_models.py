"""
Export fitted Model v2 scikit-learn/XGBoost pipelines and metadata under models/.

Each saved `.joblib` artifact is a complete end-to-end Pipeline:
    Pipeline([("imputer", SimpleImputer(strategy="mean")), ("estimator", model)])
where:
  * `imputer` (and `StandardScaler` inside LR / SVM pipelines) is fitted strictly
    on the training split (2020-2023).
  * Three validation-selected thresholds (`max_f1`, `recall_ge70`,
    `precision_ge50`) are computed strictly on the 2024 validation split.
  * The held-out test set (2025 to 2026-10-18) is NEVER used for fitting or
    threshold selection; it is evaluated once solely to verify exact probability
    reproducibility against `reports/model_comparison_predictions/*.csv`.

RESEARCH PROTOTYPE NOTICE:
  These exported models are for M.Tech research on historical NOAA GHCNh data
  for station INMU0020507 (Ahmedabad / VAAH) and are NOT operationally
  validated for real-world weather forecasting.

Outputs under models/:
  v2_{model}.joblib
  v2_{model}_metadata.json
  v2_manifest.json

Run from project root:
    .venv\\Scripts\\python.exe scripts/export_models.py
"""
from __future__ import annotations

import json
import platform
import sys
import warnings
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from thunderstorm.config import PRIMARY_DATASET, REPORTS                         # noqa: E402
from thunderstorm.future.evaluation import hourly_classification_metrics       # noqa: E402
from thunderstorm.future.models import get_models                              # noqa: E402
from train_v2_pipeline import (                                                # noqa: E402
    GAP_HOURS,
    HORIZON_H,
    RANDOM_SEED,
    TARGET_COL,
    _best_threshold,
    prepare_v2_splits,
)

MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
PRED_DIR = REPORTS / "model_comparison_predictions"

RESEARCH_DISCLAIMER = (
    "Research prototype only — evaluated on historical NOAA GHCNh observations for "
    "station INMU0020507 (Ahmedabad Airport, VAAH). Positive hits predict thunderstorm "
    "occurrence in the next hour (t+1h) using METAR TS* labels not yet independently "
    "validated against IMD or lightning network data. NOT operationally validated."
)


def _library_versions() -> dict[str, str]:
    """Collect exact installed library versions in the active environment."""
    versions = {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }
    try:
        import xgboost
        versions["xgboost"] = xgboost.__version__
    except ImportError:
        versions["xgboost"] = "not_installed"
    try:
        import shap
        versions["shap"] = shap.__version__
    except ImportError:
        versions["shap"] = "not_installed"
    return versions


def export_all_models() -> dict:
    """Fit, export, and verify all Model v2 pipelines + metadata JSONs."""
    prep = prepare_v2_splits()
    feature_cols = prep["feature_cols"]
    train_df, val_df, test_df = prep["train_df"], prep["val_df"], prep["test_df"]
    ss = prep["split_summary"]

    X_train = train_df[feature_cols].values
    y_train = train_df[TARGET_COL].to_numpy(dtype=int)
    X_val   = val_df[feature_cols].values
    y_val   = val_df[TARGET_COL].to_numpy(dtype=int)
    X_test  = test_df[feature_cols].values
    y_test  = test_df[TARGET_COL].to_numpy(dtype=int)

    n_neg_train = int((y_train == 0).sum())
    n_pos_train = int(y_train.sum())
    train_imbalance = n_neg_train / n_pos_train if n_pos_train else 1.0

    lib_versions = _library_versions()
    models_dict = get_models(imbalance_ratio=train_imbalance, random_state=RANDOM_SEED)

    manifest_entries: dict[str, dict] = {}
    for name, estimator in models_dict.items():
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="mean")),
            ("estimator", estimator),
        ])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(X_train, y_train)

        # Validation-only threshold selection (2024)
        y_val_prob = pipe.predict_proba(X_val)[:, 1]
        val_thresholds = {
            "max_f1":         round(_best_threshold(y_val, y_val_prob, "max_f1"), 6),
            "recall_ge70":    round(_best_threshold(y_val, y_val_prob, "recall_ge70", 0.70), 6),
            "precision_ge50": round(_best_threshold(y_val, y_val_prob, "precision_ge50", 0.50), 6),
        }

        joblib_path = MODELS_DIR / f"v2_{name}.joblib"
        meta_path   = MODELS_DIR / f"v2_{name}_metadata.json"
        joblib.dump(pipe, joblib_path, compress=3)

        # Verify reloaded pipeline reproduces test probabilities & saved CSVs
        reloaded = joblib.load(joblib_path)
        y_test_prob = reloaded.predict_proba(X_test)[:, 1]
        y_test_pred = (y_test_prob >= val_thresholds["max_f1"]).astype(int)
        test_metrics = hourly_classification_metrics(y_test, y_test_pred, y_test_prob)

        max_csv_prob_diff = None
        csv_path = PRED_DIR / f"{name}_predictions.csv"
        if csv_path.exists():
            saved_df = pd.read_csv(csv_path)
            max_csv_prob_diff = round(
                float(np.max(np.abs(np.round(y_test_prob, 4) - saved_df["y_prob"].to_numpy(dtype=float)))),
                6,
            )

        metadata = {
            "model_name": name,
            "model_version": "v2",
            "random_state": RANDOM_SEED,
            "artifact_joblib": str(joblib_path.relative_to(ROOT)),
            "artifact_size_bytes": int(joblib_path.stat().st_size),
            "forecast_horizon": f"{HORIZON_H}h ahead (t + {HORIZON_H}h)",
            "horizon_h": HORIZON_H,
            "target_column": TARGET_COL,
            "dataset": str(PRIMARY_DATASET.relative_to(ROOT)),
            "features": feature_cols,
            "n_features": len(feature_cols),
            "validation_thresholds": val_thresholds,
            "threshold_selection_split": f"validation ({ss['val_start']} to {ss['val_end']})",
            "split": {
                "split_strategy": "calendar_year",
                "gap_hours": GAP_HOURS,
                **ss,
            },
            "train_imbalance_neg_pos": round(train_imbalance, 4),
            "library_versions": lib_versions,
            "verified_test_reproduction": {
                "max_f1_metrics": test_metrics,
                "max_abs_diff_vs_saved_csv_y_prob": max_csv_prob_diff,
            },
            "research_disclaimer": RESEARCH_DISCLAIMER,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        manifest_entries[name] = {
            "joblib": str(joblib_path.relative_to(ROOT)),
            "metadata": str(meta_path.relative_to(ROOT)),
            "size_bytes": int(joblib_path.stat().st_size),
            "max_abs_diff_vs_csv": max_csv_prob_diff,
        }
        print(
            f"[OK] {name:<20} -> {joblib_path.relative_to(ROOT)} "
            f"({joblib_path.stat().st_size:,} B) | max_diff={max_csv_prob_diff}"
        )

    manifest = {
        "model_version": "v2",
        "n_features": len(feature_cols),
        "random_state": RANDOM_SEED,
        "forecast_horizon": f"{HORIZON_H}h ahead (t + {HORIZON_H}h)",
        "library_versions": lib_versions,
        "research_disclaimer": RESEARCH_DISCLAIMER,
        "models": manifest_entries,
    }
    manifest_path = MODELS_DIR / "v2_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[OK] Manifest -> {manifest_path.relative_to(ROOT)}")
    return manifest


if __name__ == "__main__":
    export_all_models()
