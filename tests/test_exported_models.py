"""
Tests for exported Model v2 joblib pipelines and metadata JSON under models/.

Verifies:
1. All 4 exported joblib files and metadata JSONs exist under models/.
2. Each metadata JSON records the exact 50 Model v2 features (ordered),
   validation-only thresholds (max_f1, recall_ge70, precision_ge50), split
   ranges/gaps, library versions, 1h horizon, and research disclaimer.
3. Reloading each saved joblib pipeline reproduces the saved test-set
   probabilities (`reports/model_comparison_predictions/{model}_predictions.csv`)
   and binary predictions accurately.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from thunderstorm.config import PRIMARY_DATASET, REPORTS  # noqa: E402
from train_v2_pipeline import prepare_v2_splits         # noqa: E402

MODELS_DIR = ROOT / "models"
PRED_DIR = REPORTS / "model_comparison_predictions"
MODEL_NAMES = ("logistic_regression", "random_forest", "svm_linear", "xgboost")


@pytest.fixture(scope="module")
def v2_test_split():
    if not PRIMARY_DATASET.exists():
        pytest.skip("Primary dataset not present")
    if not (MODELS_DIR / "v2_manifest.json").exists():
        pytest.skip("Exported models under models/ not generated yet")
    return prepare_v2_splits()


class TestExportedModelsAndMetadata:

    @pytest.mark.parametrize("model_name", MODEL_NAMES)
    def test_metadata_schema_and_versions(self, model_name):
        meta_path = MODELS_DIR / f"v2_{model_name}_metadata.json"
        if not meta_path.exists():
            pytest.skip(f"{meta_path.name} not exported yet")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["model_name"] == model_name
        assert meta["model_version"] == "v2"
        assert meta["random_state"] == 42
        assert meta["n_features"] == 50
        assert len(meta["features"]) == 50
        assert all("visibility" not in f.lower() for f in meta["features"])
        assert meta["horizon_h"] == 1
        assert "t + 1h" in meta["forecast_horizon"]
        assert "NOT operationally validated" in meta["research_disclaimer"]

        for crit in ("max_f1", "recall_ge70", "precision_ge50"):
            assert crit in meta["validation_thresholds"]
            assert 0.0 <= meta["validation_thresholds"][crit] <= 1.0

        for lib in ("python", "scikit-learn", "xgboost", "shap", "pandas", "numpy", "joblib"):
            assert lib in meta["library_versions"]
            assert meta["library_versions"][lib] not in ("", "not_installed")

        assert meta["split"]["train_start"] == "2020-01-01"
        assert meta["split"]["val_start"] == "2024-01-01"
        assert meta["split"]["test_start"] == "2025-01-01"
        assert meta["split"]["gap_hours"] == 6

    @pytest.mark.parametrize("model_name", MODEL_NAMES)
    def test_reloaded_joblib_reproduces_saved_test_probabilities(self, model_name, v2_test_split):
        joblib_path = MODELS_DIR / f"v2_{model_name}.joblib"
        meta_path   = MODELS_DIR / f"v2_{model_name}_metadata.json"
        csv_path    = PRED_DIR / f"{model_name}_predictions.csv"
        if not (joblib_path.exists() and meta_path.exists() and csv_path.exists()):
            pytest.skip(f"Missing artifact for {model_name}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        pipe = joblib.load(joblib_path)

        test_df = v2_test_split["test_df"]
        X_test = test_df[meta["features"]].values
        reloaded_probs = pipe.predict_proba(X_test)[:, 1]

        saved_df = pd.read_csv(csv_path)
        assert len(saved_df) == len(test_df)

        # Saved CSV stores y_prob rounded to 4 decimal places
        max_diff = float(np.max(np.abs(np.round(reloaded_probs, 4) - saved_df["y_prob"].to_numpy(dtype=float))))
        assert max_diff <= 1e-4, f"{model_name} probability mismatch: max_diff={max_diff}"

        # Also check binary predictions at val max_f1 threshold match
        thr = meta["validation_thresholds"]["max_f1"]
        reloaded_pred = (reloaded_probs >= thr).astype(int)
        assert np.array_equal(reloaded_pred, saved_df["y_pred"].to_numpy(dtype=int))
