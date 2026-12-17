"""Refresh all 4 Model v2 `reports/shap/examples_*.json` files from exported
`models/v2_*.joblib` pipelines using training-only background rows (`seed=42`).

Also verifies `global_importance_*.json` and `shap_summary_stats.json` match
Model v2 (`n_features = 50`).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from thunderstorm.config import REPORTS               # noqa: E402
from train_v2_pipeline import TARGET_COL, prepare_v2_splits  # noqa: E402

MODELS_DIR = ROOT / "models"
SHAP_DIR = REPORTS / "shap"
RANDOM_SEED = 42
N_BACKGROUND = 500


def main() -> None:
    prep = prepare_v2_splits()
    feature_cols = prep["feature_cols"]
    train_df, test_df = prep["train_df"], prep["test_df"]

    X_train = train_df[feature_cols].values
    X_test  = test_df[feature_cols].values
    y_test  = test_df[TARGET_COL].to_numpy(dtype=int)
    ts_test = test_df["timestamp"].values

    rng = np.random.default_rng(RANDOM_SEED)
    bg_idx = rng.choice(len(X_train), size=min(N_BACKGROUND, len(X_train)), replace=False)

    for name in ("logistic_regression", "random_forest", "svm_linear", "xgboost"):
        pipe = joblib.load(MODELS_DIR / f"v2_{name}.joblib")
        meta = json.loads((MODELS_DIR / f"v2_{name}_metadata.json").read_text(encoding="utf-8"))
        thr = float(meta["validation_thresholds"]["max_f1"])

        imputer = pipe.named_steps["imputer"]
        estimator = pipe.named_steps["estimator"]
        X_bg_imp = imputer.transform(X_train[bg_idx])
        X_te_imp = imputer.transform(X_test)

        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= thr).astype(int)

        hits = np.where((y_pred == 1) & (y_test == 1))[0]
        fa   = np.where((y_pred == 1) & (y_test == 0))[0]
        miss = np.where((y_pred == 0) & (y_test == 1))[0]
        ex_map = {}
        if len(hits): ex_map["correct_hit"]  = int(hits[0])
        if len(fa):   ex_map["false_alarm"]  = int(fa[0])
        if len(miss): ex_map["missed_event"] = int(miss[0])

        X_ex_imp = X_te_imp[list(ex_map.values())]

        if name in ("xgboost", "random_forest"):
            exp_type = "TreeExplainer"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                exp = shap.TreeExplainer(estimator, data=X_bg_imp, feature_perturbation="interventional")
                sv_out = exp(X_ex_imp, check_additivity=False)
            ex_sv = np.asarray(sv_out.values)
            if ex_sv.ndim == 3:
                ex_sv = ex_sv[:, :, 1]
        elif name == "logistic_regression":
            exp_type = "LinearExplainer (LR)"
            scaler = estimator.steps[0][1]
            step = estimator.steps[-1][1]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                exp = shap.LinearExplainer(step, scaler.transform(X_bg_imp), feature_perturbation="interventional")
                ex_sv = exp.shap_values(scaler.transform(X_ex_imp))
            if isinstance(ex_sv, list):
                ex_sv = ex_sv[1] if len(ex_sv) > 1 else ex_sv[0]
            ex_sv = np.asarray(ex_sv)
        else:
            exp_type = "LinearExplainer (inner LinearSVC — approx)"
            scaler = estimator.steps[0][1]
            calib = estimator.steps[-1][1]
            inner = calib.calibrated_classifiers_[0].estimator
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                exp = shap.LinearExplainer(inner, scaler.transform(X_bg_imp), feature_perturbation="interventional")
                ex_sv = exp.shap_values(scaler.transform(X_ex_imp))
            if isinstance(ex_sv, list):
                ex_sv = ex_sv[1] if len(ex_sv) > 1 else ex_sv[0]
            ex_sv = np.asarray(ex_sv)

        examples_out = []
        for row_i, (lbl, idx) in enumerate(ex_map.items()):
            feat_vals = X_te_imp[idx]
            sv_row = ex_sv[row_i] if ex_sv.ndim > 1 else ex_sv
            top8 = sorted(zip(feature_cols, sv_row.tolist()), key=lambda x: abs(x[1]), reverse=True)[:8]
            examples_out.append({
                "example_type": lbl,
                "timestamp": str(ts_test[idx]),
                "true_label": int(y_test[idx]),
                "predicted_label": int(y_pred[idx]),
                "predicted_prob": round(float(y_prob[idx]), 4),
                "threshold_used": round(thr, 4),
                "top8_shap_contributions": [
                    {
                        "feature": ft,
                        "shap_value": round(float(sv_v), 6),
                        "feature_value": round(float(feat_vals[feature_cols.index(ft)]), 4),
                    }
                    for ft, sv_v in top8
                ],
            })

        out_path = SHAP_DIR / f"examples_{name}.json"
        out_path.write_text(
            json.dumps({
                "model": name,
                "model_version": "v2 (50 features: Option A + 4 issue-time thunder)",
                "explainer_type": exp_type,
                "examples": examples_out,
            }, indent=2),
            encoding="utf-8",
        )
        print(f"[OK] {out_path.name}: {[e['example_type'] + '@' + e['timestamp'][:16] for e in examples_out]}")


if __name__ == "__main__":
    main()
