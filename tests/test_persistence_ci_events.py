"""
Tests for persistence baseline, event-level evaluation, and block-bootstrap CIs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thunderstorm.config import REPORTS  # noqa: E402
from thunderstorm.future.evaluation import (  # noqa: E402
    assign_event_preserving_day_blocks,
    block_bootstrap_confidence_intervals,
    evaluate_events,
    hourly_classification_metrics,
    persistence_predictions,
)


# ---------------------------------------------------------------------------
# 1. Persistence baseline
# ---------------------------------------------------------------------------

class TestPersistenceBaseline:

    def test_predicts_prior_hour_thunder_for_next_hour_target(self):
        idx = pd.date_range("2025-06-01 00:00", periods=6, freq="h")
        # Observed thunder at 01:00 and 02:00
        thunder = pd.Series([0.0, 1.0, 1.0, 0.0, 0.0, 0.0], index=idx, name="thunder")
        origins = idx[:5]  # predicting t+1h for each origin
        preds = persistence_predictions(thunder, origins)
        assert preds.tolist() == [0, 1, 1, 0, 0]

    def test_unobserved_prior_hour_raises_by_default(self):
        idx = pd.date_range("2025-06-01 00:00", periods=4, freq="h")
        thunder = pd.Series([0.0, np.nan, 1.0, 0.0], index=idx)
        with pytest.raises(ValueError, match="unobserved"):
            persistence_predictions(thunder, idx)

    def test_requires_datetime_index(self):
        thunder = pd.Series([0.0, 1.0, 0.0])
        with pytest.raises(ValueError, match="DatetimeIndex"):
            persistence_predictions(thunder, pd.date_range("2025-06-01", periods=3, freq="h"))


# ---------------------------------------------------------------------------
# 2. Hour-level classification helper
# ---------------------------------------------------------------------------

class TestHourlyClassificationMetrics:

    def test_exact_counts_and_none_prauc_when_no_probs(self):
        yt = np.array([0, 0, 1, 1, 0, 1])
        yp = np.array([0, 1, 1, 0, 0, 1])
        m = hourly_classification_metrics(yt, yp, y_prob=None)
        assert m["true_positives"] == 2
        assert m["false_alarms"] == 1
        assert m["missed_events"] == 1
        assert m["true_negatives"] == 2
        assert m["precision"] == pytest.approx(2 / 3, abs=1e-4)
        assert m["recall"] == pytest.approx(2 / 3, abs=1e-4)
        assert m["pr_auc"] is None

    def test_computes_prauc_when_probs_given(self):
        yt = np.array([0, 0, 1, 1])
        yp = np.array([0, 0, 1, 1])
        sc = np.array([0.1, 0.2, 0.8, 0.9])
        m = hourly_classification_metrics(yt, yp, y_prob=sc)
        assert m["pr_auc"] == 1.0


# ---------------------------------------------------------------------------
# 3. Event-level evaluation
# ---------------------------------------------------------------------------

class TestEvaluateEvents:

    def test_clusters_spells_with_quiet_hours_and_detects_persistence_delay(self):
        # Origins from 09:00..22:00 (target hours 10:00..23:00)
        origins = pd.date_range("2025-06-01 09:00", periods=14, freq="h")
        # True storms at target hours:
        #   Spell 1 (3h): 11:00, 12:00, 13:00 (origin indices 1, 2, 3)
        #   Spell 2 (1h): 18:00 (gap > 3h from 13:00 -> separate event; origin idx 8)
        y_true = np.zeros(14, dtype=int)
        y_true[[1, 2, 3, 8]] = 1

        # Persistence predicts 1 at t when hour t itself was a storm:
        # origin 10:00 (t-1 of 11:00) -> 0; 11:00 -> 1 (target 12:00); 12:00 -> 1 (target 13:00);
        # 13:00 -> 1 (target 14:00 false tail); 18:00 -> 1 (target 19:00 false-alarm episode!)
        y_pers = np.zeros(14, dtype=int)
        y_pers[[2, 3, 4, 9]] = 1

        ev = evaluate_events(origins, y_true, y_pers, horizon_h=1, quiet_hours=3, lead_tolerance_h=0)
        assert ev["n_events"] == 2
        assert ev["event_hits"] == 1       # multi-hour spell hit; 1-h spell missed
        assert ev["event_misses"] == 1
        assert ev["onset_hits"] == 0       # persistence misses every spell onset
        assert ev["onset_hit_rate"] == 0.0
        assert ev["n_alarm_episodes"] == 2
        assert ev["matched_alarm_episodes"] == 1
        assert ev["false_alarm_episodes"] == 1
        assert ev["mean_detection_offset_hours"] == 1.0  # 1 hour late (12:00 vs onset 11:00)

    def test_early_warning_lead_tolerance(self):
        origins = pd.date_range("2025-06-01 09:00", periods=8, freq="h")
        # True storm at target 13:00 (origin idx 3 = 12:00)
        y_true = np.zeros(8, dtype=int)
        y_true[3] = 1
        # Model fires 1h early at target 12:00 (origin idx 2 = 11:00)
        y_pred = np.zeros(8, dtype=int)
        y_pred[2] = 1

        strict = evaluate_events(origins, y_true, y_pred, horizon_h=1, quiet_hours=3, lead_tolerance_h=0)
        lead2  = evaluate_events(origins, y_true, y_pred, horizon_h=1, quiet_hours=3, lead_tolerance_h=2)

        assert strict["event_hits"] == 0
        assert strict["false_alarm_episodes"] == 1
        assert lead2["event_hits"] == 1
        assert lead2["false_alarm_episodes"] == 0
        assert lead2["mean_detection_offset_hours"] == -1.0

    def test_gap_of_3h_merges_and_4h_splits(self):
        origins = pd.date_range("2025-06-01 00:00", periods=15, freq="h")
        # Positive targets at hour 2, 5 (diff=3 -> same spell), and hour 9 (diff=4 -> new spell)
        y_true = np.zeros(15, dtype=int)
        y_true[[1, 4, 8]] = 1
        ev = evaluate_events(origins, y_true, y_true, horizon_h=1, quiet_hours=3)
        assert ev["n_events"] == 2
        assert ev["event_hits"] == 2
        assert ev["onset_hits"] == 2
        assert ev["event_f1"] == 1.0


# ---------------------------------------------------------------------------
# 4. Block assignment and bootstrap confidence intervals
# ---------------------------------------------------------------------------

class TestBlockBootstrapConfidenceIntervals:

    def test_midnight_crossing_spell_merges_two_dates(self):
        # 2025-06-01 22:00 -> 2025-06-02 02:00
        origins = pd.date_range("2025-06-01 22:00", periods=10, freq="h")
        # Target hours at 2025-06-01 23:00 (origin 22:00, day 1) and 2025-06-02 00:00 (origin 23:00, day 1)
        # Wait: make sure origin spans both calendar dates: origin 2025-06-01 23:00 and 2025-06-02 00:00!
        y_true = np.zeros(10, dtype=int)
        y_true[[1, 2]] = 1  # origin 2025-06-01 23:00 and origin 2025-06-02 00:00 (target diff = 1h <= 3h)
        blocks = assign_event_preserving_day_blocks(origins, y_true, horizon_h=1, quiet_hours=3)
        assert blocks[1] == blocks[2]
        assert len(np.unique(blocks)) == 1  # both days merged into 1 cluster

    def test_bootstrap_is_reproducible_and_bounds_point_estimate(self):
        rng = np.random.default_rng(123)
        origins = pd.date_range("2025-06-01 00:00", periods=240, freq="h")  # 10 days
        y_true = np.zeros(240, dtype=int)
        y_true[[10, 11, 40, 41, 90, 140, 141, 200]] = 1
        y_prob = rng.uniform(0, 0.4, size=240)
        y_prob[y_true == 1] = rng.uniform(0.5, 0.95, size=int(y_true.sum()))
        y_pred = (y_prob >= 0.45).astype(int)

        res1 = block_bootstrap_confidence_intervals(
            origins, y_true, y_pred, y_prob, n_bootstrap=100, random_state=42
        )
        res2 = block_bootstrap_confidence_intervals(
            origins, y_true, y_pred, y_prob, n_bootstrap=100, random_state=42
        )
        assert res1 == res2  # fixed seed -> exact reproducibility

        for metric_name, stats in res1["metrics"].items():
            assert stats["point"] is not None
            assert stats["ci_low"] <= stats["point"] <= stats["ci_high"], metric_name

        # Without y_prob, pr_auc must be None
        res_no_prob = block_bootstrap_confidence_intervals(
            origins, y_true, y_pred, y_prob=None, n_bootstrap=50, random_state=42
        )
        assert res_no_prob["metrics"]["pr_auc"]["point"] is None


# ---------------------------------------------------------------------------
# 5. Integration check on generated report artifacts (if present)
# ---------------------------------------------------------------------------

class TestPersistenceReportArtifacts:

    def test_report_json_and_baseline_files(self):
        rep_path = REPORTS / "step3_persistence_ci_events.json"
        if not rep_path.exists():
            pytest.skip("step3_persistence_ci_events.json not generated yet")

        data = json.loads(rep_path.read_text(encoding="utf-8"))
        assert data["test_split"]["n_rows"] == 12224
        assert data["test_split"]["n_positive_hours"] == 199
        assert data["test_split"]["n_true_storm_events"] == 67

        for key in (
            "persistence",
            "logistic_regression",
            "random_forest",
            "svm_linear",
            "xgboost",
            "naive_all_negative",
        ):
            assert key in data["results"]
            assert "hour_level" in data["results"][key]
            assert "event_level_strict" in data["results"][key]
            assert "bootstrap_95ci" in data["results"][key]

        assert data["results"]["persistence"]["hour_level"]["pr_auc"] is None
        assert data["results"]["random_forest"]["hour_level"]["pr_auc"] is not None

        # Verify persistence_predictions.csv matches test length
        pers_csv = REPORTS / "model_comparison_predictions" / "persistence_predictions.csv"
        assert pers_csv.exists()
        df_pers = pd.read_csv(pers_csv)
        assert len(df_pers) == 12224
        assert int(df_pers["y_true"].sum()) == 199
