"""Load and standardise an hourly weather CSV.

Nothing is invented or filled in here. Values are only renamed, parsed and
type-converted. Rows with an unreadable timestamp are dropped and COUNTED so
the data-quality report can tell you how many.
"""
from __future__ import annotations

import pandas as pd

from .config import ALIASES, NUMERIC_COLS, TIMESTAMP


class DataLoadError(Exception):
    """Raised with a beginner-friendly message when a file can't be used."""


def _map_columns(columns) -> dict:
    """Return {raw_column: standard_name} using the alias table."""
    lowered = {str(c).strip().lower(): c for c in columns}
    mapping = {}
    for std, candidates in ALIASES.items():
        for cand in candidates:
            if cand in lowered and lowered[cand] not in mapping:
                mapping[lowered[cand]] = std
                break
    return mapping


def load_weather_csv(source) -> tuple[pd.DataFrame, dict]:
    """Read a CSV path or uploaded file object.

    Returns (dataframe, info) where info describes what happened
    (column mapping, dropped rows, data source label).
    """
    try:
        raw = pd.read_csv(source, low_memory=False)
    except FileNotFoundError:
        raise DataLoadError(f"File not found: {source}. Put your CSV in data/raw/ and check the name.")
    except pd.errors.EmptyDataError:
        raise DataLoadError("The CSV file is empty.")
    except UnicodeDecodeError:
        raise DataLoadError("Could not read the file as text. Is it really a CSV (not .xlsx)?")
    except Exception as exc:  # last-resort friendly message
        raise DataLoadError(f"Could not read the CSV: {exc}")

    if raw.empty:
        raise DataLoadError("The CSV has headers but no rows.")

    mapping = _map_columns(raw.columns)
    if TIMESTAMP not in mapping.values():
        raise DataLoadError(
            "No timestamp column found. Rename your date/time column to one of: "
            + ", ".join(ALIASES["timestamp"])
        )

    info = {
        "raw_rows": len(raw),
        "raw_columns": list(raw.columns),
        "column_mapping": mapping,
        "unmapped_columns": [c for c in raw.columns if c not in mapping],
        "data_source": None,
    }
    if "data_source" in raw.columns:
        vals = raw["data_source"].dropna().unique()
        info["data_source"] = ", ".join(map(str, vals[:3])) if len(vals) else None

    df = raw.rename(columns=mapping)
    # Keep only the first column if two raw columns mapped to the same name
    df = df.loc[:, ~df.columns.duplicated()].copy()

    # --- timestamp ---
    parsed = pd.to_datetime(df[TIMESTAMP], errors="coerce")
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)  # keep wall-clock time, drop tz label
    info["unparseable_timestamps"] = int(parsed.isna().sum())
    df[TIMESTAMP] = parsed
    df = df.dropna(subset=[TIMESTAMP])
    if df.empty:
        raise DataLoadError("No valid timestamps could be parsed. Check the date format.")

    # --- numeric columns ---
    for col in NUMERIC_COLS:
        if col in df.columns:
            before = df[col].notna().sum()
            df[col] = pd.to_numeric(df[col], errors="coerce")
            info.setdefault("non_numeric_values", {})[col] = int(before - df[col].notna().sum())

    if "weather_code" in df.columns:
        df["weather_code"] = pd.to_numeric(df["weather_code"], errors="coerce")
    if "present_weather" in df.columns:
        df["present_weather"] = df["present_weather"].astype("string").str.strip()

    df = df.sort_values(TIMESTAMP, kind="stable").reset_index(drop=True)
    info["available_numeric"] = [c for c in NUMERIC_COLS if c in df.columns]
    info["missing_expected"] = [c for c in NUMERIC_COLS if c not in df.columns]
    return df, info
