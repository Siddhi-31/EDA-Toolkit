"""
eda_toolkit.py
──────────────
A reusable Exploratory Data Analysis (EDA) toolkit.
Drop any CSV on it and get a full console report + saved PNG charts.

Usage:
    python eda_toolkit.py --file your_data.csv
    python eda_toolkit.py --file your_data.csv --target price --corr

Dependencies:
    pip install pandas matplotlib seaborn scipy
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
import seaborn as sns
from scipy import stats

# ── Style ────────────────────────────────────────────────────────────────────
sns.set_theme(style="darkgrid", palette="mako")
plt.rcParams.update({"figure.facecolor": "#0f0f17", "axes.facecolor": "#1a1a2e",
                     "text.color": "#e2e8f0", "axes.labelcolor": "#e2e8f0",
                     "xtick.color": "#94a3b8", "ytick.color": "#94a3b8",
                     "axes.edgecolor": "#2d2d44", "grid.color": "#2d2d44"})

ACCENT = "#00f5a0"

# ── Helpers ───────────────────────────────────────────────────────────────────

def separator(title: str = "") -> None:
    width = 60
    if title:
        side = (width - len(title) - 2) // 2
        print(f"\n{'─' * side} {title} {'─' * side}")
    else:
        print("─" * width)


def load_data(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        sys.exit(f"[ERROR] File not found: {path}")
    ext = p.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(p)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(p)
    elif ext == ".parquet":
        df = pd.read_parquet(p)
    else:
        sys.exit(f"[ERROR] Unsupported file type: {ext}")
    print(f"\n✓  Loaded '{p.name}'  →  {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


# ── Report sections ───────────────────────────────────────────────────────────

def overview(df: pd.DataFrame) -> None:
    separator("OVERVIEW")
    print(f"  Shape        : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Memory usage : {df.memory_usage(deep=True).sum() / 1024:.1f} KB")
    print(f"  Duplicates   : {df.duplicated().sum():,}")
    print(f"\n  Column types:")
    for dtype, count in df.dtypes.value_counts().items():
        print(f"    {str(dtype):<12} → {count} column(s)")


def missing_values(df: pd.DataFrame) -> None:
    separator("MISSING VALUES")
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        print("  ✓ No missing values found.")
        return
    pct = (missing / len(df) * 100).round(2)
    report = pd.DataFrame({"Missing": missing, "Percent %": pct})
    print(report.to_string())


def numeric_summary(df: pd.DataFrame) -> None:
    separator("NUMERIC SUMMARY")
    num = df.select_dtypes(include="number")
    if num.empty:
        print("  No numeric columns found.")
        return
    desc = num.describe().T
    desc["skew"] = num.skew().round(3)
    desc["kurt"] = num.kurt().round(3)
    print(desc.round(3).to_string())


def categorical_summary(df: pd.DataFrame, top_n: int = 5) -> None:
    separator("CATEGORICAL SUMMARY")
    cats = df.select_dtypes(include=["object", "category", "bool"])
    if cats.empty:
        print("  No categorical columns found.")
        return
    for col in cats.columns:
        vc = cats[col].value_counts()
        print(f"\n  [{col}]  — {cats[col].nunique()} unique values")
        print(vc.head(top_n).to_string())
        if len(vc) > top_n:
            print(f"    ... and {len(vc) - top_n} more")


def outlier_report(df: pd.DataFrame, z_thresh: float = 3.0) -> None:
    separator("OUTLIERS  (z-score method)")
    num = df.select_dtypes(include="number")
    for col in num.columns:
        clean = num[col].dropna()
        z = stats.zscore(clean)
        outliers = (abs(z) > z_thresh).sum()
        if outliers:
            print(f"  {col:<30} {outliers:>5} outliers  "
                  f"(>{z_thresh}σ, {outliers/len(clean)*100:.1f}%)")
    print()


# ── Visualisations ────────────────────────────────────────────────────────────

def plot_distributions(df: pd.DataFrame, out_dir: Path) -> None:
    num = df.select_dtypes(include="number").columns.tolist()
    if not num:
        return
    cols = min(3, len(num))
    rows = -(-len(num) // cols)          # ceiling division
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4 * rows))
    axes = [axes] if rows * cols == 1 else axes.flatten()

    for i, col in enumerate(num):
        ax = axes[i]
        data = df[col].dropna()
        ax.hist(data, bins=30, color=ACCENT, alpha=0.7, edgecolor="none")
        ax.set_title(col, fontsize=11, color="#e2e8f0")
        ax.set_xlabel("")

    # hide unused axes
    for j in range(len(num), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Numeric Distributions", fontsize=14, color=ACCENT, y=1.01)
    plt.tight_layout()
    out = out_dir / "distributions.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Saved {out}")


def plot_correlation(df: pd.DataFrame, out_dir: Path) -> None:
    num = df.select_dtypes(include="number")
    if num.shape[1] < 2:
        return
    corr = num.corr()
    mask = pd.DataFrame(False, index=corr.index, columns=corr.columns)
    for i in range(len(corr)):
        for j in range(i):
            mask.iloc[i, j] = True   # lower triangle only

    fig, ax = plt.subplots(figsize=(max(8, num.shape[1]), max(6, num.shape[1] - 1)))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="mako", linewidths=.5, ax=ax,
                annot_kws={"size": 9}, cbar_kws={"shrink": .8})
    ax.set_title("Correlation Matrix", fontsize=14, color=ACCENT)
    plt.tight_layout()
    out = out_dir / "correlation.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Saved {out}")


def plot_target(df: pd.DataFrame, target: str, out_dir: Path) -> None:
    if target not in df.columns:
        print(f"  [WARN] Target column '{target}' not found — skipping target plot.")
        return
    fig = plt.figure(figsize=(12, 4))
    gs  = gridspec.GridSpec(1, 2, figure=fig)

    # Distribution
    ax1 = fig.add_subplot(gs[0])
    col_data = df[target].dropna()
    if pd.api.types.is_numeric_dtype(col_data):
        ax1.hist(col_data, bins=30, color=ACCENT, alpha=.75, edgecolor="none")
        ax1.set_title(f"'{target}' distribution", color="#e2e8f0")
    else:
        vc = col_data.value_counts().head(15)
        ax1.barh(vc.index.astype(str), vc.values, color=ACCENT, alpha=.75)
        ax1.invert_yaxis()
        ax1.set_title(f"'{target}' value counts", color="#e2e8f0")

    # Box-plot (numeric only)
    ax2 = fig.add_subplot(gs[1])
    if pd.api.types.is_numeric_dtype(col_data):
        bp = ax2.boxplot(col_data, patch_artist=True,
                         boxprops={"facecolor": ACCENT, "alpha": .5},
                         medianprops={"color": "#ffffff", "linewidth": 2},
                         whiskerprops={"color": "#94a3b8"},
                         capprops={"color": "#94a3b8"},
                         flierprops={"markerfacecolor": "#f87171", "markersize": 4})
        ax2.set_title(f"'{target}' box plot", color="#e2e8f0")
    else:
        ax2.text(.5, .5, "Box plot only\nfor numeric targets",
                 ha="center", va="center", color="#94a3b8", transform=ax2.transAxes)
        ax2.set_visible(True)

    fig.suptitle(f"Target: {target}", fontsize=13, color=ACCENT)
    plt.tight_layout()
    out = out_dir / f"target_{target}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Saved {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="EDA Toolkit — quick dataset profiling")
    parser.add_argument("--file",   required=True, help="Path to CSV / Excel / Parquet file")
    parser.add_argument("--target", default=None,  help="Target column for focused analysis")
    parser.add_argument("--corr",   action="store_true", help="Generate correlation heatmap")
    parser.add_argument("--out",    default="eda_output", help="Output directory for plots")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)

    df = load_data(args.file)
    overview(df)
    missing_values(df)
    numeric_summary(df)
    categorical_summary(df)
    outlier_report(df)

    separator("VISUALISATIONS")
    plot_distributions(df, out_dir)
    if args.corr:
        plot_correlation(df, out_dir)
    if args.target:
        plot_target(df, args.target, out_dir)

    separator()
    print(f"\n✓  EDA complete. Charts saved to ./{args.out}/\n")


if __name__ == "__main__":
    main()
