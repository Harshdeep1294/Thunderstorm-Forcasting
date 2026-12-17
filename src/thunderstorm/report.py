"""Build and export the data-quality report (Markdown + CSV + JSON)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import analysis, quality
from .config import REPORTS


def build_report(df: pd.DataFrame, info: dict | None = None) -> dict:
    info = info or {}
    iv = quality.interval_report(df)
    rpt = {
        "data_source": info.get("data_source") or "not stated in file",
        "is_synthetic": "SYNTHETIC" in str(info.get("data_source", "")).upper(),
        "overview": quality.overview(df),
        "column_mapping": info.get("column_mapping", {}),
        "unparseable_timestamps_dropped": info.get("unparseable_timestamps", 0),
        "duplicates": quality.duplicate_report(df),
        "interval": {k: v for k, v in iv.items() if k != "gaps"},
        "largest_gaps": iv["gaps"].head(10),
        "missing": quality.missing_table(df),
        "range_check": quality.range_check(df),
        "summary_stats": quality.summary_stats(df),
        "thunder_coded_hours_candidate": int(analysis.thunder_candidate_flag(df).sum()),
        "coverage_by_year": quality.coverage_by_year(df),
    }
    try:
        rpt["label_readiness"] = analysis.label_readiness(df)
    except Exception:  # e.g. no weather-code columns in this file
        rpt["label_readiness"] = pd.DataFrame()
    return rpt


def to_markdown(r: dict) -> str:
    o, d, iv = r["overview"], r["duplicates"], r["interval"]
    lines = ["# Data Quality Report", ""]
    if r["is_synthetic"]:
        lines += ["> **WARNING: SYNTHETIC DEMONSTRATION DATA - not real observations. "
                  "Do not report these numbers as research results.**", ""]
    lines += [
        f"**Data source label:** {r['data_source']}", "",
        "## 1. Coverage",
        f"- Rows: {o['rows']:,}", f"- Columns: {o['columns']}",
        f"- Start: {o['start']}", f"- End: {o['end']}",
        f"- Span: {o['span_days']} days", f"- Years present: {o['years_covered']}",
        f"- Rows dropped for unreadable timestamp: {r['unparseable_timestamps_dropped']}", "",
        "## 2. Duplicates",
        f"- Duplicate timestamps: {d['duplicate_timestamps']:,}",
        f"- Fully duplicated rows: {d['fully_duplicated_rows']:,}", "",
        "## 3. Timestamp intervals",
        f"- Most common step: {iv['expected_step']}",
        f"- % of steps equal to the common step: {iv['pct_on_expected_step']}",
        f"- Total missing steps (gaps): {iv['missing_steps_total']:,}",
        f"- Step counts: {iv['step_counts']}", "",
        "### Largest gaps", r["largest_gaps"].to_markdown(index=False) if len(r["largest_gaps"]) else "None found.", "",
        "## 3b. Coverage by year", r["coverage_by_year"].to_markdown(), "",
        "## 4. Missing values", r["missing"].to_markdown(),
        "", "Note: a blank `present_weather` means no weather phenomenon was reported (or it was not reported); "
        "the two cannot be told apart in this file.", "",
        "## 5. Plausibility range check (flagged, not altered)", r["range_check"].to_markdown(index=False), "",
        "## 6. Summary statistics", r["summary_stats"].to_markdown(), "",
        "## 7. Weather-code note",
        f"- Hours whose source weather code/text says thunderstorm: {r['thunder_coded_hours_candidate']:,}",
        "- Candidate-label counts for 1/3/6-hour targets (counting only, no model):",
        r["label_readiness"].to_markdown() if len(r["label_readiness"]) else "(not available)",
        "- These are CANDIDATE labels from the data provider. They are not validated thunderstorm "
        "targets, and rain is never assumed to be thunderstorm.", "",
    ]
    return "\n".join(lines)


def save_report(df: pd.DataFrame, info: dict | None = None, outdir: Path = REPORTS) -> dict:
    """Write data_quality_report.md/.json and missing_values.csv. Returns the file paths."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    r = build_report(df, info)
    paths = {"markdown": outdir / "data_quality_report.md",
             "json": outdir / "data_quality_report.json",
             "missing_csv": outdir / "missing_values.csv"}
    paths["markdown"].write_text(to_markdown(r), encoding="utf-8")
    r["missing"].to_csv(paths["missing_csv"])
    slim = {k: (v.to_dict() if isinstance(v, pd.DataFrame) else v) for k, v in r.items()}
    paths["json"].write_text(json.dumps(slim, indent=2, default=str), encoding="utf-8")
    return paths
