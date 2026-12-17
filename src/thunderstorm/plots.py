"""Matplotlib charts. Every function returns a Figure (works in notebook and Streamlit)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import analysis, quality
from .config import TIMESTAMP

LABELS = {
    "temperature_c": "Temperature (°C)", "dew_point_c": "Dew point (°C)",
    "humidity_pct": "Relative humidity (%)", "pressure_hpa": "Pressure (hPa)",
    "wind_speed_kmh": "Wind speed (km/h)", "wind_direction_deg": "Wind direction (°)",
    "wind_gust_kmh": "Wind gust (km/h)", "precipitation_mm": "Precipitation (mm)",
    "visibility_m": "Visibility (m)", "cloud_cover_pct": "Cloud cover (%)",
    "dew_point_depression_c": "Temp - dew point (°C)", "pressure_change_3h": "Pressure change over 3 h (hPa)",
}


def _label(c):
    return LABELS.get(c, c)


def _empty(msg):
    fig, ax = plt.subplots(figsize=(7, 2.5))
    ax.text(0.5, 0.5, msg, ha="center", va="center", wrap=True)
    ax.axis("off")
    return fig


def plot_missing_bar(df):
    mt = quality.missing_table(df)
    fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(mt))))
    ax.barh(mt.index[::-1], mt["missing_pct"][::-1], color="#d9534f")
    ax.set_xlabel("Missing (%)")
    ax.set_title("Missing values per column")
    for i, v in enumerate(mt["missing_pct"][::-1]):
        ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=8)
    ax.set_xlim(0, max(5, mt["missing_pct"].max() * 1.15))
    fig.tight_layout()
    return fig


def plot_missing_heatmap(df):
    m = quality.monthly_missing_pct(df)
    if m.empty:
        return _empty("No numeric columns to plot.")
    fig, ax = plt.subplots(figsize=(9, max(3, 0.18 * len(m) + 1.5)))
    im = ax.imshow(m.values, aspect="auto", cmap="Reds", vmin=0, vmax=100)
    ax.set_xticks(range(m.shape[1]))
    ax.set_xticklabels(m.columns, rotation=45, ha="right", fontsize=8)
    step = max(1, len(m) // 25)
    ax.set_yticks(range(0, len(m), step))
    ax.set_yticklabels(m.index[::step], fontsize=7)
    ax.set_title("Missing % by month and variable")
    fig.colorbar(im, ax=ax, label="% missing")
    fig.tight_layout()
    return fig


def plot_timeseries(df, cols, resample="D"):
    """Line chart per variable. resample: 'h' raw hourly, 'D' daily mean, 'MS' monthly mean."""
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return _empty("Selected variables are not in the dataset.")
    d = df.set_index(TIMESTAMP)[cols]
    if resample != "h":
        agg = {c: ("sum" if c == "precipitation_mm" else "mean") for c in cols}
        d = d.resample(resample).agg(agg)
    fig, axes = plt.subplots(len(cols), 1, figsize=(10, 2.3 * len(cols)), sharex=True, squeeze=False)
    for ax, c in zip(axes[:, 0], cols):
        ax.plot(d.index, d[c], lw=0.8)
        ax.set_ylabel(_label(c), fontsize=8)
        ax.grid(alpha=0.3)
    axes[0, 0].set_title("Weather trends (daily/monthly precipitation = total, others = mean)")
    fig.tight_layout()
    return fig


def plot_monthly_climatology(df, cols):
    clim = analysis.monthly_climatology(df, cols)
    if clim.empty:
        return _empty("No data.")
    n = len(clim.columns)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3), squeeze=False)
    for ax, c in zip(axes[0], clim.columns):
        ax.bar(clim.index, clim[c], color="#337ab7")
        ax.set_title(_label(c), fontsize=8)
        ax.set_xticks(range(1, 13))
        ax.tick_params(labelsize=7)
    fig.suptitle("Average by calendar month", y=1.02)
    fig.tight_layout()
    return fig


def plot_diurnal(df, cols):
    prof = analysis.diurnal_profile(df, cols)
    n = len(prof.columns)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3), squeeze=False)
    for ax, c in zip(axes[0], prof.columns):
        ax.plot(prof.index, prof[c], marker="o", ms=3)
        ax.set_title(_label(c), fontsize=8)
        ax.set_xlabel("Hour of day", fontsize=8)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)
    fig.suptitle("Average daily cycle (hour of day, as recorded in the file)", y=1.02)
    fig.tight_layout()
    return fig


def plot_distributions(df, cols):
    cols = [c for c in cols if c in df.columns]
    n = len(cols)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 2.6 * nrows), squeeze=False)
    for ax, c in zip(axes.ravel(), cols):
        ax.hist(df[c].dropna(), bins=40, color="#5cb85c")
        ax.set_title(_label(c), fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def plot_correlation(df, cols):
    corr = analysis.correlation_table(df, cols)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.index, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax)
    ax.set_title("Correlation between variables")
    fig.tight_layout()
    return fig


def plot_weather_codes(df):
    t = analysis.weather_code_table(df)
    if t.empty:
        return _empty("No numeric 'weather_code' column in this dataset.")
    fig, ax = plt.subplots(figsize=(9, max(3, 0.35 * len(t))))
    labels = [f"{r.weather_code} - {r.description_WMO}" for r in t.itertuples()]
    colors = ["#d9534f" if x else "#5bc0de" for x in t["thunder_coded"]]
    ax.barh(labels[::-1], t["count"][::-1], color=colors[::-1])
    ax.set_xscale("log")
    ax.set_xlabel("Hours (log scale)")
    ax.set_title("Weather-code frequency (red = thunderstorm-coded)")
    fig.tight_layout()
    return fig


def plot_thunder_by(df, by):
    t = analysis.thunder_by_period(df, by)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(t.index.astype(str), t["thunder_coded_hours"], color="#d9534f")
    ax.set_ylabel("Thunder-coded hours")
    ax.set_xlabel(by)
    ax.set_title(f"Thunderstorm-coded hours by {by} (candidate labels, not validated)")
    fig.tight_layout()
    return fig


def plot_rain_vs_thunder(result):
    if not result.get("available"):
        return _empty(result.get("reason", "Not available"))
    ct = result["crosstab"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ct.plot(kind="bar", ax=ax, color=["#5bc0de", "#d9534f"], rot=0)
    ax.set_yscale("log")
    ax.set_ylabel("Hours (log scale)")
    ax.set_xlabel("")
    ax.set_title("Rain reports vs thunderstorm reports (rain does NOT imply thunder)", fontsize=9)
    fig.tight_layout()
    return fig


def plot_present_weather_codes(df, top=15):
    t = analysis.present_weather_code_table(df, top)
    if t.empty:
        return _empty("No present-weather codes in this dataset.")
    fig, ax = plt.subplots(figsize=(9, max(3, 0.32 * len(t))))
    labels = [f"{r.code}  ({r.meaning})" for r in t.itertuples()]
    ax.barh(labels[::-1], t["hours_reported"][::-1], color=["#d9534f" if x else "#5bc0de" for x in t["thunder"][::-1]])
    ax.set_xscale("log")
    ax.set_xlabel("Hours reported (log scale)")
    ax.set_title("Most common present-weather codes (red = thunderstorm)")
    fig.tight_layout()
    return fig


def plot_pre_event(df):
    prof = analysis.pre_event_profile(df)
    if prof.empty:
        return _empty("No thunderstorm onsets found.")
    vars_ = [c for c in ["dew_point_depression_c", "humidity_pct", "temperature_c", "pressure_change_3h"] if c in prof.columns]
    order = [i for i in prof.index if "ordinary" not in i]
    fig, axes = plt.subplots(1, len(vars_), figsize=(3.4 * len(vars_), 3.2), squeeze=False)
    for ax, c in zip(axes[0], vars_):
        ax.plot(range(len(order)), prof.loc[order, c], marker="o", color="#d9534f", label="before thunder onset")
        ax.axhline(prof.loc[prof.index[0], c], color="grey", ls="--", label="ordinary hours")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([o.replace(" before onset", "").replace("at onset", "0 h") for o in order], fontsize=8)
        ax.set_title(_label(c), fontsize=8)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Average conditions in the hours leading up to a thunderstorm report (descriptive, not a model)", y=1.03, fontsize=9)
    fig.tight_layout()
    return fig


def plot_coverage_by_year(df):
    c = quality.coverage_by_year(df)
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.bar(c.index.astype(str), c["coverage_pct"], color="#337ab7")
    ax.set_ylabel("% of hours with data")
    ax.set_ylim(0, 100)
    ax.set_title("Data coverage by year")
    ax.tick_params(axis="x", rotation=60, labelsize=8)
    fig.tight_layout()
    return fig
