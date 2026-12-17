"""1-hour-ahead (t + 1h) thunderstorm inference using exported Model v2 pipelines.

RESEARCH PROTOTYPE NOTICE
-------------------------
This module supports M.Tech research on historical NOAA GHCNh data for station
INMU0020507 (Ahmedabad Airport, VAAH). Positive alerts predict thunderstorm
occurrence in the next hour (``t + 1 h``) using METAR-derived ``TS*`` labels
not yet independently validated against IMD or lightning network data.
It is NOT operationally validated for real-world weather forecasting.

Design rules
------------
* Never refits imputers, scalers, or classifiers — only loads pre-fitted
  exported pipelines and validation-selected thresholds from ``models/``.
* Reuses ``analysis.hourly_regular`` and ``future.features`` helpers so
  inference features match training identically.
* Enforces ``assert_regular_hourly_index`` and ``assert_no_target_leakage``
  before scoring.
* Preserves unobserved hours as ``NaN`` (never coerced to ``0``) and raises
  explicit ``PredictionInputError`` when inputs are invalid, incomplete, or
  outside plausible meteorological bounds.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd

from thunderstorm.analysis import hourly_regular
from thunderstorm.config import IEM_STATION, PROJECT_ROOT, TIMESTAMP, VALID_RANGES
from thunderstorm.future.evaluation import persistence_predictions
from thunderstorm.future.features import (
    add_cyclical_time_features,
    add_issue_time_thunder_features,
    add_lag_and_trend_features,
    assert_no_target_leakage,
    assert_regular_hourly_index,
)

MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODELS = ("logistic_regression", "random_forest", "svm_linear", "xgboost")
REQUIRED_MET_COLS = (
    "temperature_c",
    "dew_point_c",
    "humidity_pct",
    "pressure_hpa",
    "wind_speed_kmh",
    "wind_direction_deg",
)
LAG_HOURS = (1, 3, 6)
MIN_CONSECUTIVE_HOURS = 7   # t - 6h .. t inclusive for lag6h / chg6h context
CAP_HOURS = 168

RESEARCH_DISCLAIMER = (
    "Research prototype only — evaluated on historical NOAA GHCNh data for station "
    "INMU0020507 (Ahmedabad Airport, VAAH). Positive hits predict thunderstorm occurrence "
    "in the next hour (t + 1h) using METAR TS* labels not yet independently validated "
    "against IMD or lightning network data. NOT operationally validated."
)


class PredictionInputError(ValueError):
    """Raised when an inference observation window fails validation."""


# ---------------------------------------------------------------------------
# Artifact loading (no refitting)
# ---------------------------------------------------------------------------

def load_exported_model(
    model_name: str,
    models_dir: Path | str = MODELS_DIR,
) -> tuple[object, dict]:
    """Load an exported Model v2 ``joblib`` pipeline and its metadata JSON."""
    mdir = Path(models_dir)
    joblib_path = mdir / f"v2_{model_name}.joblib"
    meta_path   = mdir / f"v2_{model_name}_metadata.json"

    if not joblib_path.exists():
        raise FileNotFoundError(
            f"Exported model pipeline not found: {joblib_path}. "
            "Run scripts/export_models.py first."
        )
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Exported model metadata not found: {meta_path}. "
            "Run scripts/export_models.py first."
        )

    pipeline = joblib.load(joblib_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return pipeline, metadata


def load_all_exported_models(
    model_names: Iterable[str] = DEFAULT_MODELS,
    models_dir: Path | str = MODELS_DIR,
) -> dict[str, tuple[object, dict]]:
    """Load all requested exported Model v2 pipelines and metadata dicts."""
    return {name: load_exported_model(name, models_dir=models_dir) for name in model_names}


# ---------------------------------------------------------------------------
# Input validation & feature engineering (reuses training functions)
# ---------------------------------------------------------------------------

def _validate_raw_history(
    history_df: pd.DataFrame,
    issue_time: pd.Timestamp | str | None,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Validate schema, timestamps, plausible ranges, and resolve issue_time."""
    if not isinstance(history_df, pd.DataFrame) or history_df.empty:
        raise PredictionInputError(
            "history_df must be a non-empty DataFrame with at least 7 hourly rows."
        )

    if TIMESTAMP not in history_df.columns:
        raise PredictionInputError(
            f"Required timestamp column '{TIMESTAMP}' is missing from history_df."
        )

    missing_met = [c for c in REQUIRED_MET_COLS if c not in history_df.columns]
    if missing_met:
        raise PredictionInputError(
            f"Missing required meteorological column(s): {missing_met}."
        )

    has_wx_col = any(c in history_df.columns for c in ("present_weather", "weather_code", "thunder"))
    if not has_wx_col:
        raise PredictionInputError(
            "history_df must include 'present_weather', 'weather_code', or 'thunder' "
            "to derive issue-time thunder state (rain columns are never a valid proxy)."
        )

    df = history_df.copy()
    parsed_ts = pd.to_datetime(df[TIMESTAMP], errors="coerce")
    if parsed_ts.isna().any():
        n_bad = int(parsed_ts.isna().sum())
        raise PredictionInputError(
            f"Found {n_bad} unparseable/missing timestamp(s) in '{TIMESTAMP}'."
        )
    df[TIMESTAMP] = parsed_ts
    df = df.sort_values(TIMESTAMP).reset_index(drop=True)

    # Plausible meteorological range checks (flag and reject invalid sensor readings)
    for col in REQUIRED_MET_COLS:
        if col not in VALID_RANGES:
            continue
        lo, hi = VALID_RANGES[col]
        vals = pd.to_numeric(df[col], errors="coerce")
        if (df[col].notna() & vals.isna()).any():
            raise PredictionInputError(f"Column '{col}' contains non-numeric values.")
        df[col] = vals
        bad_mask = vals.notna() & ((vals < lo) | (vals > hi))
        if bad_mask.any():
            bad_vals = vals[bad_mask].tolist()[:5]
            raise PredictionInputError(
                f"Column '{col}' has value(s) outside plausible range [{lo}, {hi}]: {bad_vals}."
            )

    # Validate raw thunder values if passed directly without weather codes
    if "thunder" in df.columns and not ("present_weather" in df.columns or "weather_code" in df.columns):
        th_vals = pd.to_numeric(df["thunder"], errors="coerce")
        if (df["thunder"].notna() & th_vals.isna()).any():
            raise PredictionInputError("Column 'thunder' contains non-numeric values.")
        invalid_th = th_vals.dropna()[~th_vals.dropna().isin([0.0, 1.0])]
        if len(invalid_th) > 0:
            raise PredictionInputError(
                f"Column 'thunder' may only contain 0, 1, or NaN; found {invalid_th.tolist()[:5]}."
            )
        df["thunder"] = th_vals

    # Resolve target issue hour and slice strictly <= end of issue hour (never peek past issue_time)
    if issue_time is None:
        issue_hour = df[TIMESTAMP].max().floor("h")
    else:
        parsed_issue = pd.to_datetime(issue_time, errors="coerce")
        if pd.isna(parsed_issue):
            raise PredictionInputError(f"Invalid issue_time: {issue_time!r}.")
        issue_hour = pd.Timestamp(parsed_issue).floor("h")

    # Never use observations from hours after issue_hour
    df = df[df[TIMESTAMP].dt.floor("h") <= issue_hour].copy()
    if df.empty:
        raise PredictionInputError(
            f"No observations found at or before issue_time {issue_hour}."
        )
    return df, issue_hour


def _to_regular_hourly_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Convert validated raw history rows to a regular hourly grid preserving NaN."""
    if "present_weather" in df.columns or "weather_code" in df.columns:
        return hourly_regular(df, list(REQUIRED_MET_COLS))

    # Direct thunder column path (when caller already passes 0/1/NaN thunder state)
    d = df.set_index(TIMESTAMP)
    d.index = d.index.floor("h")
    h = d[list(REQUIRED_MET_COLS)].groupby(level=0).mean()
    h["thunder"] = d["thunder"].groupby(level=0).max()
    return h.asfreq("h")


def prepare_inference_features(
    history_df: pd.DataFrame,
    expected_features: list[str],
    *,
    issue_time: pd.Timestamp | str | None = None,
    cap_hours: int = CAP_HOURS,
    require_contiguous_7h_thunder: bool = True,
    override_hours_since_last_thunder: float | None = None,
) -> tuple[pd.DataFrame, pd.Timestamp, int]:
    """Validate window and compute the single-row feature DataFrame at ``issue_time``.

    Parameters
    ----------
    require_contiguous_7h_thunder : bool
        When True (default, for CSV/dataset/live windows), all 7 hours
        ``t-6h..t`` must have non-null thunder observations.  When False (for
        4-anchor manual entry at ``t, t-1h, t-3h, t-6h``), unentered hours
        (``t-2h, t-4h, t-5h``) remain ``NaN`` rather than being faked as 0,
        and thunder state is checked strictly at ``t, t-1h, t-3h``.
    override_hours_since_last_thunder : float or None
        Optional explicit recency value (e.g. from manual entry when prior hours
        ``> 3h`` were not observed).
    """
    df_hist, issue_hour = _validate_raw_history(history_df, issue_time)
    h = _to_regular_hourly_grid(df_hist)

    if len(h) < MIN_CONSECUTIVE_HOURS:
        raise PredictionInputError(
            f"At least {MIN_CONSECUTIVE_HOURS} consecutive hourly observations (t-6h to t) "
            f"are required for lag/change features; got {len(h)} grid hour(s)."
        )

    # The issue hour itself must be observed. Previously, a selected issue_time
    # later than the last available row could pass the history-length check and
    # fail later with an unhelpful KeyError when selecting the feature row.
    if issue_hour not in h.index:
        latest = h.index.max()
        earliest = h.index.min()
        raise PredictionInputError(
            f"No weather observation exists for the selected issue hour {issue_hour}. "
            f"Available history spans {earliest} to {latest}. Choose an hour present "
            "in the dataset, or use the live-fetch/manual input mode for a current forecast."
        )

    # Check the required 7-hour lag window ending at issue_hour has no gaps
    required_window = pd.date_range(
        issue_hour - pd.Timedelta(hours=MIN_CONSECUTIVE_HOURS - 1),
        issue_hour,
        freq="h",
    )
    missing_hours = [ts for ts in required_window if ts not in h.index]
    if missing_hours:
        raise PredictionInputError(
            f"Missing hourly grid timestamp(s) inside required 7-hour window ending at "
            f"{issue_hour}: {[str(t) for t in missing_hours]}."
        )

    if require_contiguous_7h_thunder:
        window_slice = h.loc[required_window]
        if window_slice["thunder"].isna().any():
            bad_ts = [str(ts) for ts in window_slice.index[window_slice["thunder"].isna()]]
            raise PredictionInputError(
                f"Unobserved thunder state (NaN) inside required 7-hour window ending at "
                f"{issue_hour}: {bad_ts}. Unobserved hours are never assumed negative."
            )
    else:
        for k in (0, 1, 3):
            ts_k = issue_hour - pd.Timedelta(hours=k)
            if pd.isna(h.loc[ts_k, "thunder"]):
                raise PredictionInputError(
                    f"Unobserved thunder state (NaN) at required offset {ts_k} "
                    f"for issue_time {issue_hour}."
                )

    # Meteorological readings may be intermittently missing in live METAR/ASOS
    # feeds. The exported Model v2 artifacts contain a SimpleImputer fitted on
    # the training split, so isolated missing values can safely be imputed at
    # inference time. Still reject a variable that is entirely absent from the
    # seven-hour window: that would leave no current evidence for that input.
    met_window = h.loc[required_window, list(REQUIRED_MET_COLS)]
    all_missing_met = [col for col in REQUIRED_MET_COLS if met_window[col].notna().sum() == 0]
    if all_missing_met:
        raise PredictionInputError(
            "No usable meteorological reading was received in the required 7-hour "
            f"window for: {all_missing_met}. Fetch a longer window or try another input source."
        )

    thunder_flag = h["thunder"]
    h_df = h[list(REQUIRED_MET_COLS)].reset_index()
    h_df.columns = [TIMESTAMP] + list(REQUIRED_MET_COLS)
    assert_regular_hourly_index(h_df, ts_col=TIMESTAMP)

    h_df = add_lag_and_trend_features(h_df, list(REQUIRED_MET_COLS), lags=LAG_HOURS)
    h_df = add_cyclical_time_features(h_df, ts_col=TIMESTAMP)
    h_df = add_issue_time_thunder_features(
        h_df, thunder_flag, ts_col=TIMESTAMP, cap_hours=cap_hours
    )
    if override_hours_since_last_thunder is not None:
        val = float(min(max(override_hours_since_last_thunder, 0.0), float(cap_hours)))
        h_df.loc[h_df[TIMESTAMP] == issue_hour, "hours_since_last_thunder"] = val

    built_cols = [c for c in h_df.columns if c != TIMESTAMP]
    assert_no_target_leakage(built_cols, allow_issue_time_thunder=True)

    missing_expected = [c for c in expected_features if c not in built_cols]
    if missing_expected:
        raise PredictionInputError(
            f"Built inference features do not cover model metadata features: {missing_expected}."
        )

    h_df = h_df.set_index(TIMESTAMP)
    row_df = h_df.loc[[issue_hour], expected_features]
    # Leave intermittent numeric NaNs in place: each exported Model v2
    # artifact is a fitted Pipeline with its training-split SimpleImputer.
    # This preserves training/inference parity and avoids inventing live values.

    pers_pred = int(persistence_predictions(thunder_flag, [issue_hour], allow_nan=False)[0])
    return row_df, issue_hour, pers_pred


# ---------------------------------------------------------------------------
# Single-hour SHAP feature contributions (with graceful fallback)
# ---------------------------------------------------------------------------

def compute_single_hour_shap(
    pipeline: object,
    X_row: np.ndarray,
    feature_names: list[str],
    model_name: str,
    *,
    top_k: int = 8,
) -> dict:
    """Compute top SHAP feature drivers for one sample from an exported Pipeline.

    Uses zero-leakage model-native explainers without refitting or reloading
    training data:
      * Random Forest / XGBoost -> ``TreeExplainer`` (tree_path_dependent).
      * Logistic Regression     -> ``LinearExplainer`` on StandardScaler step
                                   against zero mean (exact training mean).
      * SVM (Linear)            -> ``LinearExplainer`` on inner ``LinearSVC``
                                   (decision margin approximation).
    """
    try:
        import shap
    except ImportError:
        return {"available": False, "reason": "shap package is not installed."}

    try:
        imputer = pipeline.named_steps.get("imputer") if hasattr(pipeline, "named_steps") else None
        estimator = pipeline.named_steps.get("estimator") if hasattr(pipeline, "named_steps") else pipeline
        X_imp = imputer.transform(X_row) if imputer is not None else X_row

        note = ""
        if model_name in ("xgboost", "random_forest"):
            explainer_name = f"TreeExplainer ({model_name})"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                exp = shap.TreeExplainer(estimator)
                sv_out = exp(X_imp, check_additivity=False)
            sv = np.asarray(sv_out.values)
            if sv.ndim == 3:
                sv = sv[:, :, 1]
            row_sv = sv[0]
            note = (
                "Probability contributions (Random Forest) or log-odds contributions (XGBoost) "
                "using tree_path_dependent Shapley values."
            )
        elif model_name == "logistic_regression" and hasattr(estimator, "steps"):
            explainer_name = "LinearExplainer (LogisticRegression)"
            scaler = estimator.steps[0][1]
            lr_step = estimator.steps[-1][1]
            X_sc = scaler.transform(X_imp)
            bg_zero = np.zeros((1, X_sc.shape[1]), dtype=float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                exp = shap.LinearExplainer(lr_step, bg_zero)
                sv = np.asarray(exp.shap_values(X_sc))
            if sv.ndim == 3:
                sv = sv[:, :, 1]
            row_sv = sv[0] if sv.ndim == 2 else sv
            note = "Exact linear log-odds contributions centered at training-split StandardScaler mean."
        elif model_name == "svm_linear" and hasattr(estimator, "steps"):
            explainer_name = "LinearExplainer (inner LinearSVC — approximation)"
            scaler = estimator.steps[0][1]
            calib = estimator.steps[-1][1]
            inner = (
                calib.calibrated_classifiers_[0].estimator
                if hasattr(calib, "calibrated_classifiers_")
                else calib.base_estimator
            )
            X_sc = scaler.transform(X_imp)
            bg_zero = np.zeros((1, X_sc.shape[1]), dtype=float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                exp = shap.LinearExplainer(inner, bg_zero)
                sv = np.asarray(exp.shap_values(X_sc))
            if sv.ndim == 3:
                sv = sv[:, :, 1]
            row_sv = sv[0] if sv.ndim == 2 else sv
            note = (
                "Approximation on inner LinearSVC decision margin (isotonic calibration layer "
                "bypassed); centered at training-split StandardScaler mean."
            )
        else:
            return {
                "available": False,
                "reason": f"Unsupported model structure for automatic SHAP: {model_name}.",
            }

        ranked = sorted(
            zip(feature_names, row_sv.tolist(), X_imp[0].tolist()),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:top_k]

        return {
            "available": True,
            "explainer": explainer_name,
            "note": note,
            "top_features": [
                {
                    "feature": ft,
                    "shap_value": round(float(sv_val), 6),
                    "feature_value": round(float(raw_val), 4),
                }
                for ft, sv_val, raw_val in ranked
            ],
        }
    except Exception as exc:  # pragma: no cover - defensive fallback
        return {"available": False, "reason": f"SHAP computation skipped: {exc}"}


# ---------------------------------------------------------------------------
# End-to-end 1-hour-ahead prediction entry point
# ---------------------------------------------------------------------------

def predict_next_hour(
    history_df: pd.DataFrame,
    *,
    issue_time: pd.Timestamp | str | None = None,
    model_names: Iterable[str] = DEFAULT_MODELS,
    models_dir: Path | str = MODELS_DIR,
    include_shap: bool = True,
    top_k_shap: int = 8,
    require_contiguous_7h_thunder: bool = True,
    override_hours_since_last_thunder: float | None = None,
) -> dict:
    """Run 1-hour-ahead (``t + 1h``) thunderstorm prediction from hourly history.

    Parameters
    ----------
    history_df : pd.DataFrame
        Short history of hourly observations ending at (or containing)
        ``issue_time``.  Must span at least 7 consecutive hours (``t-6h..t``)
        and contain valid ranges for the 6 base meteorological variables plus
        ``present_weather`` / ``weather_code`` / ``thunder``.
    issue_time : Timestamp, str, or None
        Forecast issue timestamp ``t`` (predicts ``t + 1 h``).  Defaults to
        the latest timestamp in ``history_df``.
    model_names : iterable of str
        Exported Model v2 names to run.
    models_dir : Path or str
        Directory containing exported ``v2_*.joblib`` and metadata JSONs.
    include_shap : bool
        Whether to compute top single-hour SHAP drivers per model.
    top_k_shap : int
        Number of top SHAP contributors to return per model.
    """
    loaded = load_all_exported_models(model_names=model_names, models_dir=models_dir)
    first_meta = next(iter(loaded.values()))[1]
    expected_features = first_meta["features"]
    cap_hours = int(first_meta.get("hours_since_last_thunder_cap_h", CAP_HOURS))

    X_row_df, issue_hour, pers_pred = prepare_inference_features(
        history_df,
        expected_features,
        issue_time=issue_time,
        cap_hours=cap_hours,
        require_contiguous_7h_thunder=require_contiguous_7h_thunder,
        override_hours_since_last_thunder=override_hours_since_last_thunder,
    )
    X_row = X_row_df.values

    target_hour = issue_hour + pd.Timedelta(hours=1)
    model_outputs: dict[str, dict] = {}

    for name, (pipeline, meta) in loaded.items():
        if meta["features"] != expected_features:
            raise PredictionInputError(
                f"Feature list mismatch in metadata for exported model '{name}'."
            )
        prob = float(pipeline.predict_proba(X_row)[0, 1])
        thresholds = meta["validation_thresholds"]
        alerts = {
            crit: {
                "threshold": round(float(thr), 6),
                "decision": "yes" if prob >= float(thr) else "no",
            }
            for crit, thr in thresholds.items()
        }
        shap_info = (
            compute_single_hour_shap(
                pipeline, X_row, expected_features, name, top_k=top_k_shap
            )
            if include_shap
            else {"available": False, "reason": "SHAP disabled by caller."}
        )
        model_outputs[name] = {
            "model_version": meta.get("model_version", "v2"),
            "probability": round(prob, 6),
            "alerts": alerts,
            "shap_top_drivers": shap_info,
        }

    return {
        "research_disclaimer": RESEARCH_DISCLAIMER,
        "station": f"INMU0020507 ({IEM_STATION}, Ahmedabad Airport)",
        "horizon_h": 1,
        "forecast_horizon": "1h ahead (t + 1h)",
        "issue_time": str(issue_hour),
        "predicted_target_hour": str(target_hour),
        "n_history_hours_used": int(len(history_df)),
        "latest_input_timestamp": str(pd.to_datetime(history_df[TIMESTAMP]).max()),
        "input_data_source": (
            " | ".join(
                map(str, history_df["data_source"].dropna().astype(str).unique()[:3])
            )
            if "data_source" in history_df.columns and history_df["data_source"].notna().any()
            else "User-provided or uploaded weather history"
        ),
        "persistence_baseline": {
            "prior_hour_thunder": pers_pred,
            "alert": "yes" if pers_pred == 1 else "no",
            "note": "Deterministic 1-h rule: predicts thunder at t + 1h if thunder observed at t.",
        },
        "models": model_outputs,
    }
