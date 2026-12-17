"""Model registry for thunderstorm forecasting experiments.

LAPTOP-SAFETY NOTES
-------------------
All models are configured to run on a standard Windows laptop without
freezing or running out of memory:

* Random Forest : ``n_jobs=1`` (avoids Windows joblib multiprocessing
  issues), ``n_estimators=300``, no depth limit.
* SVM           : Uses ``LinearSVC`` wrapped in ``CalibratedClassifierCV``
  (isotonic calibration gives well-calibrated probabilities).  LinearSVC
  is O(n) in training rows — the full RBF-kernel SVC is O(n²) and would
  be too slow on 25 k+ rows.
* XGBoost       : ``n_jobs=1``, ``tree_method="hist"`` (fast histogram-
  based algorithm, low memory).  Imported lazily so the module loads
  even when xgboost is not installed.

IMBALANCE HANDLING
------------------
Thunderstorms are rare (~1–2 % of hours).  Every model uses
``class_weight='balanced'`` or its XGBoost equivalent
(``scale_pos_weight``) so the minority class is not overwhelmed.
The imbalance ratio is computed from the TRAINING split only and passed
to the model at construction time.

USAGE
-----
Use ``get_models(imbalance_ratio)`` to get a dict of untrained estimators.
The imbalance_ratio is the negative:positive ratio from the training set.

    from thunderstorm.future.models import get_models
    models = get_models(imbalance_ratio=89.0)
    # then loop, fit, evaluate ...
"""
from __future__ import annotations


def get_models(imbalance_ratio: float = 1.0, random_state: int = 42) -> dict:
    """Return a dict of untrained, laptop-safe model objects.

    Parameters
    ----------
    imbalance_ratio : float
        Negative-to-positive ratio computed from the TRAINING split.
        Used to set ``scale_pos_weight`` in XGBoost.
        For scikit-learn models ``class_weight='balanced'`` is used instead
        (it recomputes this internally, so the value does not need to be passed).
    random_state : int
        Seed for reproducible results.

    Returns
    -------
    dict mapping model name (str) → untrained estimator.
    XGBoost is included only when the ``xgboost`` package is installed;
    if it is missing the dict will not have an ``xgboost`` key and the
    caller should log a warning rather than crashing.
    """
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    models: dict = {}

    # ------------------------------------------------------------------
    # 1. Logistic Regression — linear baseline; fast; well-calibrated.
    # ------------------------------------------------------------------
    models["logistic_regression"] = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),
    )

    # ------------------------------------------------------------------
    # 2. Random Forest — non-linear; handles mixed units without scaling.
    # n_jobs=1 avoids Windows joblib multiprocessing issues.
    # ------------------------------------------------------------------
    models["random_forest"] = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=1,       # safe on Windows (no fork-based parallelism)
        max_features="sqrt",
        min_samples_leaf=5,
    )

    # ------------------------------------------------------------------
    # 3. SVM (Linear) — fast linear SVM with probability calibration.
    # Full RBF-kernel SVC is O(n²) and too slow/memory-heavy for 25 k rows.
    # LinearSVC is O(n); CalibratedClassifierCV adds isotonic calibration
    # so we get reliable predict_proba() output.
    # ------------------------------------------------------------------
    linear_svc = LinearSVC(
        max_iter=2000,
        class_weight="balanced",
        random_state=random_state,
        C=0.1,          # slight regularisation; keeps training fast
    )
    models["svm_linear"] = make_pipeline(
        StandardScaler(),
        CalibratedClassifierCV(linear_svc, cv=3, method="isotonic"),
    )

    # ------------------------------------------------------------------
    # 4. XGBoost — gradient-boosted trees; powerful on tabular data.
    # Loaded lazily so the module still imports when xgboost is missing.
    # tree_method="hist" is fast and low-memory on Windows.
    # scale_pos_weight replaces class_weight for XGBoost.
    # ------------------------------------------------------------------
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=imbalance_ratio,   # handles class imbalance
            tree_method="hist",                 # fast, low RAM
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=1,                           # safe on Windows
            verbosity=0,
        )
    except ImportError:
        pass   # caller checks whether "xgboost" key is present

    return models


def available_model_names() -> list[str]:
    """Return the names of all models that can currently be built.

    Useful for logging: shows whether XGBoost is available before training.
    """
    return list(get_models().keys())

