from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# FILES AND GENERAL SETTINGS
# ---------------------------------------------------------------------------
OUT_DIR = Path(r"C:\Software\Thesys")
MACHINED_PATH = OUT_DIR / "MACHINED.csv"
BUILT_PATH = OUT_DIR / "BUILT.csv"

# Sample names used in legends, axes and tables
NAME_BUILT = "B27-B"
NAME_MACH = "B27-M"

# Common ending of all figure titles
TITLE_SUFFIX = "As-Built vs. Machined B27"

COLOR_BUILT = "#1f77b4"
COLOR_MACH = "#d62728"
COLOR_DIFF = "#2ca02c"

N_BINS = 40
N_QQ = 99
N_THRESHOLD_POINTS = 100

# (CSV column, file stem, logarithmic metric axis, display title)
METRICS = [
    ("Voxel count", "Voxel_count", True, "Voxel Count"),
    ("Volume (mm3)", "Volume_mm3", True, "Volume (mm³)"),
    ("Surface Area (voxel-wise) (mm2)", "Surface_Area_mm2", True,
     "Surface Area (mm²)"),
    ("Volume/Surface Area (voxel-wise) (mm)", "Volume_to_Surface_Area_mm",
     False, "Volume/Surface Area (mm)"),
    ("Feret Min (mm)", "Feret_Min_mm", False, "Feret Min (mm)"),
    ("Feret Mean (mm)", "Feret_Mean_mm", False, "Feret Mean (mm)"),
    ("Feret Max (mm)", "Feret_Max_mm", False, "Feret Max (mm)"),
    ("Sphericity", "Sphericity", False, "Sphericity"),
]


def load_dragonfly_csv(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, sep=";", header=0, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(path, sep=";", header=0, encoding="latin-1")

    df.columns = [
        str(c).replace("³", "3").replace("²", "2").strip()
        for c in df.columns
    ]

    numeric_cols = [name for name, _, _, _ in METRICS]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Voxel count", "Volume (mm3)"]).reset_index(drop=True)
    df["Voxel count"] = np.rint(df["Voxel count"]).astype(np.int64)
    return df


def abs_value_formatter(value, pos):
    return f"{abs(value):g}"


# ---------------------------------------------------------------------------
# GRAPH I: EMPIRICAL CUMULATIVE DISTRIBUTION (LARGEST TO SMALLEST)
# ---------------------------------------------------------------------------
def plot_ecdf(ax, b_vals, m_vals, col_name, title, use_log=False):
    b_desc = np.sort(b_vals)[::-1]
    m_desc = np.sort(m_vals)[::-1]

    ax.step(
        b_desc, np.arange(1, len(b_desc) + 1) / len(b_desc),
        color=COLOR_BUILT, linewidth=2,
        label=f"{NAME_BUILT} (n={len(b_vals)}, median={np.median(b_vals):.4g})"
    )
    ax.step(
        m_desc, np.arange(1, len(m_desc) + 1) / len(m_desc),
        color=COLOR_MACH, linewidth=2, linestyle="--",
        label=f"{NAME_MACH} (n={len(m_vals)}, median={np.median(m_vals):.4g})"
    )

    if use_log and np.min(b_desc) > 0 and np.min(m_desc) > 0:
        ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_ylim(0, 1)
    ax.set_xlabel(col_name)
    ax.set_ylabel("Cumulative fraction of defects")
    ax.set_title(f"Empirical cumulative distribution: {title}")
    ax.grid(True, alpha=0.3)
    # Legend moved to the top left of the graph
    ax.legend(loc="upper left", fontsize=8)


# ---------------------------------------------------------------------------
# GRAPH II: BACK-TO-BACK HISTOGRAM AND PERCENTILES
# ---------------------------------------------------------------------------
def plot_vertical_histogram(ax, b_vals, m_vals, col_name, use_log=False):
    lo = min(np.min(b_vals), np.min(m_vals))
    hi = max(np.max(b_vals), np.max(m_vals))
    log_axis = use_log and lo > 0

    if log_axis:
        edges = np.geomspace(lo, hi, N_BINS + 1)
    else:
        edges = np.linspace(lo, hi, N_BINS + 1)
    heights = np.diff(edges)

    datasets = [
        (b_vals, COLOR_BUILT, -1),
        (m_vals, COLOR_MACH, +1),
    ]
    max_percent = 0.0

    for vals, color, side in datasets:
        counts, _ = np.histogram(vals, bins=edges)
        percent = 100.0 * counts / len(vals)
        max_percent = max(max_percent, np.max(percent))

        ax.barh(
            edges[:-1], side * percent,
            height=heights, align="edge",
            color=color, alpha=0.50, edgecolor="white", linewidth=0.3
        )

    ax.axvline(0, color="black", linewidth=0.8)
    x_lim = 1.12 * max_percent
    ax.set_xlim(-x_lim, x_lim)
    if log_axis:
        ax.set_yscale("log")

    for vals, side in [(b_vals, -1), (m_vals, +1)]:
        for percentile in (10, 25, 40, 60, 75, 90):
            y = np.percentile(vals, percentile)
            x_end = side * x_lim
            ax.plot([0, x_end], [y, y], color="black",
                    linestyle="--", linewidth=0.8)
            ax.text(x_end * 0.99, y, f"P{percentile}",
                    fontsize=6.5,
                    ha="left" if side < 0 else "right", va="bottom")

    for vals, color, side in datasets:
        median = np.median(vals)
        ax.plot([0, side * x_lim], [median, median],
                color=color, linestyle="--", linewidth=2.2, zorder=5)

    ax.xaxis.set_major_formatter(FuncFormatter(abs_value_formatter))
    ax.set_xlabel("Percentage of defects in each bin (%)")
    ax.set_ylabel(col_name)
    ax.set_title("Distribution and percentile analysis")
    ax.grid(True, axis="both", alpha=0.3)
    ax.legend(
        handles=[
            Patch(facecolor=COLOR_BUILT, alpha=0.50, label=NAME_BUILT),
            Patch(facecolor=COLOR_MACH, alpha=0.50, label=NAME_MACH),
            Line2D([0], [0], color="black", linestyle="--",
                   label="Percentile reference lines"),
            Line2D([0], [0], color=COLOR_BUILT, linestyle="--",
                   linewidth=2.2, label=f"{NAME_BUILT} median"),
            Line2D([0], [0], color=COLOR_MACH, linestyle="--",
                   linewidth=2.2, label=f"{NAME_MACH} median"),
        ],
        loc="upper right", fontsize=7
    )


# ---------------------------------------------------------------------------
# GRAPH III: QUANTILE-QUANTILE (Q-Q) PLOT
# ---------------------------------------------------------------------------
def plot_qq(ax, b_vals, m_vals, col_name, title, use_log=False):
    percentiles = np.linspace(1, 99, N_QQ)
    b_q = np.percentile(b_vals, percentiles)
    m_q = np.percentile(m_vals, percentiles)

    ax.scatter(b_q, m_q, s=16, alpha=0.7, color=COLOR_DIFF,
               edgecolors="none", label="Corresponding percentiles")

    # Use common limits and a 1:1 reference line.
    low = min(np.min(b_q), np.min(m_q))
    high = max(np.max(b_q), np.max(m_q))
    if use_log and low > 0:
        ax.set_xscale("log")
        ax.set_yscale("log")
        line = np.geomspace(low, high, 200)
    else:
        line = np.linspace(low, high, 200)

    ax.plot(line, line, color="black", linestyle="--",
            linewidth=1.5, label="1:1 agreement")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xlabel(f"{NAME_BUILT} quantiles: {col_name}")
    ax.set_ylabel(f"{NAME_MACH} quantiles: {col_name}")
    ax.set_title(f"Q–Q plot: {title}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)


# ---------------------------------------------------------------------------
# GRAPH IV (split in two panels: B27-B and B27-M)
# The selected metric is plotted against defect volume. For the Volume metric,
# sphericity is used as the characteristic to avoid plotting volume against itself.
# Each dataset has its own panel and colour bar, with identical axes limits so
# the two heat maps can be compared directly.
# ---------------------------------------------------------------------------
def plot_hexbin_panel(ax, data, x_col, y_col, cmap, name,
                      x_lim, y_lim, x_label, y_label, title):
    use_extent = x_lim[0] < x_lim[1] and y_lim[0] < y_lim[1]
    extent = (np.log10(x_lim[0]), np.log10(x_lim[1]), y_lim[0], y_lim[1]) \
        if use_extent else None

    hb = ax.hexbin(
        data[x_col], data[y_col], gridsize=45, xscale="log",
        mincnt=1, bins="log", cmap=cmap, extent=extent
    )
    cbar = ax.figure.colorbar(hb, ax=ax, pad=0.02)
    cbar.set_label("log10(number of defects per bin)")

    ax.set_xscale("log")
    ax.set_xlim(x_lim)
    if y_lim[0] < y_lim[1]:
        ax.set_ylim(y_lim)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(f"{name}: {title} (n={len(data):,})", color="black")
    ax.grid(True, which="both", alpha=0.25)


def plot_metric_vs_defect_size(ax_b, ax_m, df_b, df_m, metric, col_name):
    if metric == "Volume (mm3)":
        x_col = "Volume (mm3)"
        y_col = "Sphericity"
        x_label = "Defect volume (mm³)"
        y_label = "Sphericity"
        title = "Sphericity versus defect size"
    else:
        x_col = "Volume (mm3)"
        y_col = metric
        x_label = "Defect volume (mm³)"
        y_label = col_name
        title = f"{col_name} versus defect size"

    b = df_b[[x_col, y_col]].dropna()
    m = df_m[[x_col, y_col]].dropna()
    b = b[b[x_col] > 0]
    m = m[m[x_col] > 0]

    if b.empty or m.empty:
        for ax in (ax_b, ax_m):
            ax.text(0.5, 0.5, "Insufficient valid data",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
        return

    # Common limits so both heat maps share the same axes
    combined_x = np.concatenate([b[x_col].to_numpy(), m[x_col].to_numpy()])
    x_lim = (combined_x.min(), combined_x.max())
    y_lim = (min(b[y_col].min(), m[y_col].min()),
             max(b[y_col].max(), m[y_col].max()))

    plot_hexbin_panel(ax_b, b, x_col, y_col, "Blues", NAME_BUILT,
                      x_lim, y_lim, x_label, y_label, title)
    plot_hexbin_panel(ax_m, m, x_col, y_col, "Reds", NAME_MACH,
                      x_lim, y_lim, x_label, y_label, title)


# ---------------------------------------------------------------------------
# GRAPH V: CUMULATIVE METRIC VERSUS COMMON MINIMUM VOXEL-COUNT THRESHOLD
# For each threshold T, sum the selected metric for defects with voxel count >= T.
# ---------------------------------------------------------------------------
def cumulative_metric_above_voxel_threshold(df, metric, thresholds):
    voxel_counts = df["Voxel count"].to_numpy()
    values = df[metric].to_numpy(dtype=float)
    valid = np.isfinite(voxel_counts) & np.isfinite(values)
    voxel_counts = voxel_counts[valid]
    values = values[valid]

    order = np.argsort(voxel_counts)
    voxel_counts = voxel_counts[order]
    values = values[order]

    # Suffix sums allow efficient calculation for every threshold.
    suffix = np.concatenate([np.cumsum(values[::-1])[::-1], [0.0]])
    indices = np.searchsorted(voxel_counts, thresholds, side="left")
    return suffix[indices]


def plot_metric_vs_size_threshold(ax, df_b, df_m, metric, col_name):
    all_vox = np.concatenate([
        df_b["Voxel count"].to_numpy(),
        df_m["Voxel count"].to_numpy()
    ])
    all_vox = all_vox[np.isfinite(all_vox) & (all_vox > 0)]
    if len(all_vox) == 0:
        ax.set_visible(False)
        return

    min_vox = max(1, int(np.min(all_vox)))
    max_vox = int(np.max(all_vox))
    if min_vox == max_vox:
        thresholds = np.array([min_vox])
    else:
        thresholds = np.unique(
            np.rint(np.geomspace(min_vox, max_vox,
                                 N_THRESHOLD_POINTS)).astype(int)
        )

    b_sum = cumulative_metric_above_voxel_threshold(df_b, metric, thresholds)
    m_sum = cumulative_metric_above_voxel_threshold(df_m, metric, thresholds)

    ax.plot(thresholds, b_sum, color=COLOR_BUILT, linewidth=2,
            label=NAME_BUILT)
    ax.plot(thresholds, m_sum, color=COLOR_MACH, linewidth=2,
            linestyle="--", label=NAME_MACH)
    if min_vox > 0 and max_vox > min_vox:
        ax.set_xscale("log")
    ax.set_xlabel("Minimum defect size (voxel count)")
    ax.set_ylabel(f"Cumulative sum of {col_name}")
    ax.set_title("Cumulative metric above a common size threshold",
                 color="black")
    ax.grid(True, which="both", alpha=0.3)

    # Cumulative area between the two curves, integrated over log10(threshold)
    # (trapezoidal rule) using the absolute difference, so areas on the two
    # sides of a crossing do not cancel. It is normalised by its final value,
    # so it runs from 0 to 1 (fraction of the total discrepancy accumulated
    # up to each size threshold).
    log_x = np.log10(thresholds.astype(float))
    abs_diff = np.abs(b_sum - m_sum)

    cum_area = np.zeros(len(thresholds), dtype=float)
    for i in range(1, len(thresholds)):
        dx = log_x[i] - log_x[i - 1]
        cum_area[i] = cum_area[i - 1] + 0.5 * (abs_diff[i] + abs_diff[i - 1]) * dx

    total_area = cum_area[-1]
    if total_area > 0:
        cum_area_norm = cum_area / total_area
    else:
        cum_area_norm = cum_area

    ax2 = ax.twinx()
    ax2.plot(thresholds, cum_area_norm, color=COLOR_DIFF, linewidth=2,
             zorder=10, label="Cumulative area between curves")
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("Normalised cumulative area between curves (0-1)",
                   color=COLOR_DIFF)
    ax2.tick_params(axis="y", colors=COLOR_DIFF)

    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, fontsize=8,
              loc="best")


# ---------------------------------------------------------------------------
# OUTPUT FIGURES AND SUMMARY (six panels per metric)
# ---------------------------------------------------------------------------
def save_metric_figure(df_b, df_m, col_name, file_stem, use_log, title,
                       out_dir=OUT_DIR):
    b_vals = df_b[col_name].dropna().to_numpy()
    m_vals = df_m[col_name].dropna().to_numpy()

    fig, axes = plt.subplots(3, 2, figsize=(16, 17), dpi=150)
    ax = axes.ravel()

    plot_ecdf(ax[0], b_vals, m_vals, col_name, title, use_log)
    plot_vertical_histogram(ax[1], b_vals, m_vals, col_name, use_log)
    plot_qq(ax[2], b_vals, m_vals, col_name, title, use_log)
    # Heat maps: B27-B (ax[3]) and B27-M (ax[4]) in separate panels
    plot_metric_vs_defect_size(ax[3], ax[4], df_b, df_m, col_name, col_name)
    plot_metric_vs_size_threshold(ax[5], df_b, df_m, col_name, col_name)

    fig.suptitle(f"{title} - {TITLE_SUFFIX}", fontsize=16,
                 fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    path = out_dir / f"consistency_{file_stem}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def save_global_totals_figure(df_b, df_m, out_dir=OUT_DIR):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=150)

    counts = [len(df_b), len(df_m)]
    axes[0].bar([NAME_BUILT, NAME_MACH], counts,
                color=[COLOR_BUILT, COLOR_MACH], alpha=0.8, width=0.5)
    axes[0].set_title("Total defect count")
    axes[0].set_ylabel("Number of defects")
    axes[0].grid(True, axis="y", alpha=0.3)
    for i, value in enumerate(counts):
        axes[0].text(i, value, f"{value:,}",
                     ha="center", va="bottom", fontweight="bold")

    volumes = [
        df_b["Volume (mm3)"].sum(),
        df_m["Volume (mm3)"].sum()
    ]
    axes[1].bar([NAME_BUILT, NAME_MACH], volumes,
                color=[COLOR_BUILT, COLOR_MACH], alpha=0.8, width=0.5)
    axes[1].set_title("Total defect volume (mm³)")
    axes[1].set_ylabel("Total volume (mm³)")
    axes[1].grid(True, axis="y", alpha=0.3)
    for i, value in enumerate(volumes):
        axes[1].text(i, value, f"{value:.4g}",
                     ha="center", va="bottom", fontweight="bold")

    fig.suptitle(f"Defects summary - {TITLE_SUFFIX}",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    path = out_dir / "consistency_00_Global_Totals.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved: {path}")


def build_summary_table(df_b, df_m):
    rows = []
    for col_name, _, _, _ in METRICS:
        b = df_b[col_name].dropna()
        m = df_m[col_name].dropna()
        ks_stat, ks_p = stats.ks_2samp(b, m)
        rows.append({
            "Metric": col_name,
            f"{NAME_BUILT} Median": b.median(),
            f"{NAME_MACH} Median": m.median(),
            "Median difference (%)": (
                (m.median() - b.median()) / b.median() * 100
                if b.median() != 0 else np.nan
            ),
            f"{NAME_BUILT} P90": np.percentile(b, 90),
            f"{NAME_MACH} P90": np.percentile(m, 90),
            "K-S statistic": ks_stat,
            "K-S p-value": ks_p,
        })
    return pd.DataFrame(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_m = load_dragonfly_csv(MACHINED_PATH)
    df_b = load_dragonfly_csv(BUILT_PATH)

    for col_name, file_stem, use_log, title in METRICS:
        save_metric_figure(
            df_b, df_m, col_name, file_stem, use_log, title, OUT_DIR
        )

    save_global_totals_figure(df_b, df_m, OUT_DIR)

    summary = build_summary_table(df_b, df_m)
    print("\n--- Consistency summary ---")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()