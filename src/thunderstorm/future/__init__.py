"""ML stage modules: target construction, feature engineering, evaluation.

These modules are used by scripts/run_baseline.py and the test suite.

Sub-modules
-----------
targets.py    — builds 1/3/6-hour forecast targets from the thunder flag;
                enforces the rule that unobserved hours are NEVER assumed
                negative and that rain columns are NEVER used as the target.
features.py   — lag / change / cyclical features; leakage guards; provenance
                documentation helper.
evaluation.py — chronological_split (fraction-based, baseline-compatible)
                and calendar_year_split (year-aligned, recommended);
                classification metrics.
models.py     — untrained model registry (Logistic Regression, RF, SVM,
                XGBoost). Import lazily; install libraries before use.
predict.py    — 1-hour-ahead (t + 1h) inference from a short hourly window
                using exported Model v2 pipelines under models/.
"""
