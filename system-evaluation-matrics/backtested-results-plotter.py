import argparse
import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRIC_ALIASES = {
    "Cumulative Return": ["Cumulative Return", "Cumulative Return Pct", "Cumulative Return %"],
    "ROI": ["ROI", "ROI Pct", "ROI %"],
    "Buy-and-Hold Cumulative Return": [
        "Buy-and-Hold Cumulative Return", "Buy and Hold Cumulative Return",
        "BAH Cum Return", "bah_cum_return",
    ],
    "Hit Ratio": ["Hit Ratio", "Hit Ratio Pct", "Hit Ratio %"],
    "Sharpe Ratio": ["Sharpe Ratio", "Sharpe"],
    "Sortino Ratio": ["Sortino Ratio", "Sortino"],
    "Sterling Ratio": ["Sterling Ratio", "Sterling"],
    "Maximum Drawdown": ["Maximum Drawdown", "Max Drawdown", "Maximum Drawdown Pct", "Max Drawdown Pct"],
    "Calmar Ratio": ["Calmar Ratio", "Calmar"],
}
PERCENT_METRICS = {
    "Cumulative Return", "ROI", "Buy-and-Hold Cumulative Return",
    "Hit Ratio", "Maximum Drawdown",
}

REQUIRED_METRICS = [
    "Cumulative Return", "ROI", "Hit Ratio", "Sharpe Ratio",
    "Sortino Ratio", "Sterling Ratio", "Maximum Drawdown", "Calmar Ratio",
]
LOSS_ORIENTED = {"Maximum Drawdown"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 10,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})


def find_column(columns, candidates):
    normalized = {str(c).strip().lower().replace("_", " ").replace("-", " "): c
                  for c in columns}
    for candidate in candidates:
        key = candidate.lower().replace("_", " ").replace("-", " ")
        if key in normalized:
            return normalized[key]
    return None


def numeric_metric(series, percent=False):
    if pd.api.types.is_numeric_dtype(series):
        values = series.astype(float)
    else:
        cleaned = series.astype("string").str.strip()
        cleaned = cleaned.str.replace("%", "", regex=False).str.replace(",", "", regex=False)
        values = pd.to_numeric(cleaned, errors="coerce")
    if percent:
        values = values / 100.0
    return values


def save_both(fig, stem, output_dir):
    names = []
    for extension in (".png", ".pdf"):
        path = output_dir / f"{stem}{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        names.append(str(path))
    plt.close(fig)
    return names


def format_value(value, metric):
    if pd.isna(value):
        return "N/A"
    if metric in {"Cumulative Return", "ROI", "Hit Ratio", "Maximum Drawdown"}:
        return f"{value:.2%}"
    return f"{value:.3f}"


def select_csv_file():
    script_dir = Path(__file__).resolve().parent
    candidates = sorted(
        script_dir.rglob("summary*.csv"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    initial_dir = candidates[0].parent if candidates else script_dir
    initial_file = candidates[0].name if candidates else ""

    root = tk.Tk()
    root.withdraw()
    root.wm_attributes("-topmost", True)
    try:
        selected = filedialog.askopenfilename(
            title="Select backtest summary CSV",
            initialdir=str(initial_dir),
            initialfile=initial_file,
            filetypes=[("Summary CSV files", "summary*.csv")],
        )
    finally:
        root.destroy()
    return Path(selected) if selected else None


def main():
    parser = argparse.ArgumentParser(description="Generate cross-asset backtest result plots.")
    parser.add_argument("csv", nargs="?", type=Path, help="Summary CSV path (opens a file selector if omitted)")
    args = parser.parse_args()
    csv_path = args.csv if args.csv else select_csv_file()
    if csv_path is None:
        print("No summary CSV selected. Exiting.")
        return
    csv_path = csv_path.expanduser().resolve()

    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV could not be found: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"CSV is empty and contains no assets: {csv_path}")

    asset_col = find_column(df.columns, [
        "Asset", "Ticker", "Symbol", "Instrument", "Pair", "Crypto", "Asset Name"
    ])
    if asset_col is None:
        raise KeyError("Required asset column could not be found. "
                       f"Detected columns: {list(df.columns)}")

    metric_columns = {}
    for metric in REQUIRED_METRICS:
        col = find_column(df.columns, METRIC_ALIASES[metric])
        if col is not None:
            metric_columns[metric] = col

    buy_hold_col = find_column(df.columns, METRIC_ALIASES["Buy-and-Hold Cumulative Return"])
    if buy_hold_col is not None:
        metric_columns["Buy-and-Hold Cumulative Return"] = buy_hold_col

    if not metric_columns:
        raise KeyError("No required performance metric columns could be found. "
                       f"Detected columns: {list(df.columns)}")

    assets = df[asset_col].astype("string").str.strip()
    missing_assets = assets.isna() | (assets.str.len() == 0)
    if missing_assets.any():
        raise ValueError(f"Missing asset name(s) in rows: {df.index[missing_assets].tolist()}")

    work = pd.DataFrame(index=pd.Index(assets, name=str(asset_col)))
    for metric, col in metric_columns.items():
        work[metric] = numeric_metric(df[col], percent=metric in PERCENT_METRICS).to_numpy()

    if work.index.duplicated().any():
        raise ValueError("Asset column contains duplicate asset names; all assets must be uniquely identifiable.")

    results_dir = csv_path.parent
    output_dir = results_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Available performance metrics:", list(metric_columns.keys()))
    print("Missing performance metrics:", [m for m in REQUIRED_METRICS if m not in metric_columns])
    print("Detected columns:", list(df.columns))
    print("Asset column:", asset_col)

    missing_count = work.isna().sum()
    print("Missing values by metric:")
    for metric in work.columns:
        print(f"  {metric}: {int(missing_count[metric])}")

    assets_in_csv = set(work.index.astype(str))
    if len(work.index) != len(assets_in_csv):
        raise ValueError("Validation failed: asset count differs from unique asset count.")

    sort_metric = "Cumulative Return" if "Cumulative Return" in work.columns else work.columns[0]
    if work[sort_metric].notna().any():
        sorted_assets = work[sort_metric].sort_values(ascending=True, na_position="first").index
    else:
        sorted_assets = work.index

    # Heatmap: per-metric robust normalization, with missing values displayed as N/A.
    metrics = list(work.columns)
    heat_data = work.reindex(sorted_assets).loc[:, metrics]
    heat_color = np.zeros(heat_data.shape)
    for j, metric in enumerate(metrics):
        vals = heat_data[metric]
        finite = vals.dropna()
        if finite.empty:
            heat_color[:, j] = np.nan
        elif finite.max() == finite.min():
            heat_color[:, j] = np.where(vals.isna(), np.nan, 0.5)
        else:
            normalized = (vals - finite.min()) / (finite.max() - finite.min())
            heat_color[:, j] = normalized.where(vals.notna()).to_numpy()
            if metric in LOSS_ORIENTED:
                heat_color[:, j] = 1.0 - heat_color[:, j]

    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#D9D9D9")
    fig, ax = plt.subplots(figsize=(max(9, 1.15 * len(metrics) + 4), max(5, 0.42 * len(sorted_assets) + 2)))
    masked = np.ma.masked_invalid(heat_color)
    image = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(metrics)), labels=metrics, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(sorted_assets)), labels=sorted_assets)
    ax.set_xlabel("Performance Metric")
    ax.set_ylabel("Asset")
    ax.set_title("Cross-Asset Performance Summary")
    ax.grid(False)

    for i in range(len(sorted_assets)):
        for j, metric in enumerate(metrics):
            value = heat_data.iloc[i, j]
            text = "N/A" if pd.isna(value) else format_value(value, metric)
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    color="#111111", fontweight="semibold")
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02, label="Relative metric level (0–1)")
    fig.tight_layout()

    generated = save_both(fig, "cross_asset_heatmap", output_dir)

    # Small-multiple dot plots.
    ncols = 2
    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.2 * nrows), squeeze=False)
    for idx, metric in enumerate(metrics):
        ax = axes[idx // ncols, idx % ncols]
        ordered = work.reindex(sorted_assets)
        y = np.arange(len(sorted_assets))
        values = ordered[metric].to_numpy(dtype=float)
        present = ~np.isnan(values)
        ax.scatter(values[present], y[present], s=38, color="#1F4E79", edgecolor="white", zorder=3)
        for yi, value in zip(y, values):
            if np.isnan(value):
                ax.text(0, yi, "N/A", ha="center", va="center", fontsize=8,
                        color="#9C0006", bbox=dict(facecolor="#F4CCCC", edgecolor="none", pad=1.5))
        ax.axvline(0, color="#777777", linewidth=1.0, linestyle="--", zorder=1)
        ax.set_yticks(y, labels=sorted_assets)
        ax.set_title(metric)
        ax.set_xlabel("Value")
        ax.grid(axis="x", linestyle=":", alpha=0.45)
        ax.grid(axis="y", visible=False)
    for idx in range(len(metrics), nrows * ncols):
        axes[idx // ncols, idx % ncols].axis("off")
    fig.suptitle("Cross-Asset Metric Dot Plots", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    generated += save_both(fig, "cross_asset_dotplots", output_dir)

    palette = ["#1F4E79", "#C55A11"]

    # Cumulative Return and ROI bar chart.
    bar_metrics = [m for m in ("Cumulative Return", "ROI") if m in work.columns]
    if bar_metrics:
        fig, ax = plt.subplots(figsize=(11, 6))
        x = np.arange(len(sorted_assets))
        width = 0.8 / len(bar_metrics)
        for k, metric in enumerate(bar_metrics):
            values = work.reindex(sorted_assets)[metric].to_numpy(dtype=float)
            percent_values = values * 100
            offsets = x + (k - (len(bar_metrics) - 1) / 2) * width
            bars = ax.bar(offsets, np.nan_to_num(percent_values, nan=0.0), width,
                          label=metric, color=palette[k], edgecolor="#333333", linewidth=0.5)
            for bar, value in zip(bars, percent_values):
                if np.isnan(value):
                    ax.text(bar.get_x() + bar.get_width() / 2, 0, "N/A",
                            ha="center", va="bottom", fontsize=8, color="#9C0006")
                else:
                    label_y = (0, 8) if bar.get_height() >= 0 else (0, -8)
                    ax.annotate(f"{value:.2f}",
                                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                                xytext=label_y, textcoords="offset points",
                                ha="center", va="bottom" if bar.get_height() >= 0 else "top",
                                fontsize=8)
        ax.axhline(0, color="#333333", linewidth=0.8)
        ax.set_xticks(x, labels=sorted_assets, rotation=0)
        ax.set_xlabel("Asset")
        ax.set_ylabel("Return & ROI (%)")
        ax.set_title("Cumulative Return and ROI Across Assets")
        ax.legend(frameon=False, ncol=len(bar_metrics))
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        fig.tight_layout()
        generated += save_both(fig, "cumulative_return_roi", output_dir)

    # DQN versus Buy-and-Hold cumulative return comparison.
    comparison_metrics = [
        ("Cumulative Return", "DQN Cumulative Return"),
        ("Buy-and-Hold Cumulative Return", "Buy-and-Hold Cumulative Return"),
    ]
    if all(metric in work.columns for metric, _ in comparison_metrics):
        fig, ax = plt.subplots(figsize=(11, 6))
        x = np.arange(len(sorted_assets))
        width = 0.36
        comparison_colors = ["#1F4E79", "#548235"]

        for k, (metric, label) in enumerate(comparison_metrics):
            ratios = work.reindex(sorted_assets)[metric].to_numpy(dtype=float)
            percent_values = ratios * 100
            offsets = x + (k - 0.5) * width
            bars = ax.bar(
                offsets, np.nan_to_num(percent_values, nan=0.0), width,
                label=label, color=comparison_colors[k],
                edgecolor="#333333", linewidth=0.5,
            )
            for bar, value in zip(bars, percent_values):
                if np.isnan(value):
                    ax.annotate(
                        "N/A", xy=(bar.get_x() + bar.get_width() / 2, 0),
                        xytext=(0, 5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, color="#9C0006",
                    )
                else:
                    offset = (0, 5) if value >= 0 else (0, -5)
                    ax.annotate(
                        f"{value:,.1f}%",
                        xy=(bar.get_x() + bar.get_width() / 2, value),
                        xytext=offset, textcoords="offset points",
                        ha="center", va="bottom" if value >= 0 else "top",
                        fontsize=8,
                    )

        ax.axhline(0, color="#333333", linewidth=0.8)
        ax.set_xticks(x, labels=sorted_assets, rotation=0)
        ax.set_xlabel("Asset")
        ax.set_ylabel("Cumulative Return (%)")
        ax.set_title("DQN vs Buy-and-Hold Cumulative Return Across Assets")
        ax.legend(frameon=False, loc="upper left")
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        fig.tight_layout()
        generated += save_both(fig, "dqn_vs_buy_and_hold_cumulative_return", output_dir)

    # Risk-adjusted ratios.
    ratio_metrics = [m for m in ("Sharpe Ratio", "Sortino Ratio", "Sterling Ratio", "Calmar Ratio")
                     if m in work.columns]
    if ratio_metrics:
        fig, ax = plt.subplots(figsize=(12, 6.5))
        x = np.arange(len(sorted_assets))
        width = 0.8 / len(ratio_metrics)
        colors = ["#1F4E79", "#548235", "#BF9000", "#7030A0"]
        for k, metric in enumerate(ratio_metrics):
            values = work.reindex(sorted_assets)[metric].to_numpy(dtype=float)
            offsets = x + (k - (len(ratio_metrics) - 1) / 2) * width
            bars = ax.bar(offsets, np.nan_to_num(values, nan=0.0), width,
                          label=metric, color=colors[k], edgecolor="#333333", linewidth=0.5)
            for bar, value in zip(bars, values):
                if np.isnan(value):
                    ax.text(bar.get_x() + bar.get_width() / 2, 0, "N/A",
                            ha="center", va="bottom", fontsize=8, color="#9C0006")
                else:
                    label_y = (0, 8) if bar.get_height() >= 0 else (0, -8)
                    ax.annotate(f"{value:.3f}",
                                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                                xytext=label_y, textcoords="offset points",
                                ha="center", va="bottom" if bar.get_height() >= 0 else "top",
                                fontsize=8, rotation=90)
        ax.axhline(0, color="#333333", linewidth=0.8)
        ax.set_xticks(x, labels=sorted_assets, rotation=0)
        ax.set_xlabel("Asset")
        ax.set_ylabel("Ratio(%)")
        ax.set_title("Risk-Adjusted Ratios Across Assets")
        ax.legend(frameon=False, ncol=len(ratio_metrics))
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        fig.tight_layout()
        generated += save_both(fig, "risk_adjusted_ratios", output_dir)

    print("Output directory:", str(output_dir))
    print("Generated files:")
    for name in generated:
        print(name)
    missing_assets_final = [a for a in sorted_assets if a not in assets_in_csv]
    if missing_assets_final:
        raise ValueError(f"Asset validation failed; missing assets: {missing_assets_final}")
    print("Cross-asset plots generated successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
