"""
stats_service.py – Statistical analysis using pandas + scipy.
Returns computed stats AND chart buffers for use in both the web app and PDF.
"""
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import pandas as pd
import numpy as np
from scipy import stats as scipy_stats
from models.schemas import ColumnStats, DatasetOverview


# ── Palette ───────────────────────────────────────────────────────────────────
_BLUE    = "#2e4a8f"
_ACCENT  = "#e85d26"
_GREY    = "#f4f6fa"
_COLORS  = ["#2e4a8f", "#e85d26", "#3a7ca5", "#f4a261", "#2a9d8f",
            "#e76f51", "#457b9d", "#e9c46a", "#264653", "#a8dadc"]


def _r(value: object, decimals: int = 4) -> float:
    """Safely convert any numpy scalar to a plain Python float, rounded."""
    return float(round(float(value), decimals))  # type: ignore[arg-type]


# ── Column type detection ─────────────────────────────────────────────────────
# Type label constants
TYPE_NUMERIC     = "Numeric"
TYPE_CATEGORICAL = "Categorical"
TYPE_DATETIME    = "Datetime"
TYPE_SKIP        = "Skip"
ALL_TYPES        = [TYPE_NUMERIC, TYPE_CATEGORICAL, TYPE_DATETIME, TYPE_SKIP]


def detect_column_types(df: pd.DataFrame) -> dict[str, str]:
    """
    Auto-detect column types. Returns {col_name: type_label}.
    Type labels are one of: Numeric, Categorical, Datetime, Skip.
    This dict can be shown to the user for review/override before analysis.
    """
    col_types: dict[str, str] = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            col_types[col] = TYPE_NUMERIC
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            col_types[col] = TYPE_DATETIME
        else:
            try:
                pd.to_datetime(df[col])
                col_types[col] = TYPE_DATETIME
            except Exception:
                col_types[col] = TYPE_CATEGORICAL
    return col_types


def _detect_col_types(df: pd.DataFrame) -> tuple[list, list, list]:
    """Internal helper — splits detect_column_types() result into three lists."""
    col_types = detect_column_types(df)
    numeric_cols     = [c for c, t in col_types.items() if t == TYPE_NUMERIC]
    categorical_cols = [c for c, t in col_types.items() if t == TYPE_CATEGORICAL]
    datetime_cols    = [c for c, t in col_types.items() if t == TYPE_DATETIME]
    return numeric_cols, categorical_cols, datetime_cols


def _iqr_outliers(series: pd.Series) -> int:  # type: ignore[type-arg]
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return int(((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum())


# ── Chart generators ──────────────────────────────────────────────────────────

def make_distribution_plots(df: pd.DataFrame, numeric_cols: list[str]) -> dict[str, io.BytesIO]:
    """Histogram + KDE curve for each numeric column. Returns {col: BytesIO}."""
    charts: dict[str, io.BytesIO] = {}
    for col in numeric_cols:
        s = df[col].dropna()
        if len(s) < 2:
            continue
        fig, ax = plt.subplots(figsize=(3.2, 2.2))
        ax.hist(s, bins=30, color=_BLUE, edgecolor="white",
                linewidth=0.4, density=True, alpha=0.75, label="Histogram")
        # KDE overlay
        kde_x = np.linspace(float(s.min()), float(s.max()), 300)
        kde = scipy_stats.gaussian_kde(s)
        ax.plot(kde_x, kde(kde_x), color=_ACCENT, linewidth=1.8, label="KDE")
        ax.axvline(float(s.mean()),   color=_ACCENT, linewidth=1.2,
                   linestyle="--", alpha=0.8, label=f"Mean {s.mean():.3g}")
        ax.axvline(float(s.median()), color="#2a9d8f", linewidth=1.2,
                   linestyle=":",  alpha=0.8, label=f"Median {s.median():.3g}")
        ax.set_title(col, fontsize=9, fontweight="bold", pad=4)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, loc="upper right")
        ax.set_xlabel("")
        fig.tight_layout(pad=0.8)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        charts[col] = buf
    return charts


def make_box_plots(df: pd.DataFrame, numeric_cols: list[str]) -> dict[str, io.BytesIO]:
    """Box plot for each numeric column highlighting IQR and outliers."""
    charts: dict[str, io.BytesIO] = {}
    for col in numeric_cols:
        s = df[col].dropna()
        if len(s) < 2:
            continue
        fig, ax = plt.subplots(figsize=(3.2, 1.6))
        bp = ax.boxplot(
            s, vert=False, patch_artist=True, widths=0.5,
            flierprops=dict(marker="o", markersize=3,
                            markerfacecolor=_ACCENT, markeredgecolor=_ACCENT, alpha=0.5),
            medianprops=dict(color=_ACCENT, linewidth=2),
            boxprops=dict(facecolor=_BLUE, alpha=0.3, color=_BLUE),
            whiskerprops=dict(color=_BLUE),
            capprops=dict(color=_BLUE),
        )
        ax.set_title(col, fontsize=9, fontweight="bold", pad=4)
        ax.tick_params(labelsize=7)
        ax.set_yticks([])
        fig.tight_layout(pad=0.8)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        charts[col] = buf
    return charts


def make_correlation_heatmap(df: pd.DataFrame, numeric_cols: list[str]) -> io.BytesIO | None:
    """Full correlation heatmap for all numeric columns."""
    if len(numeric_cols) < 2:
        return None
    corr = df[numeric_cols].corr()
    n = len(numeric_cols)
    fig_size = max(5.0, n * 0.55)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.82))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)  # upper triangle mask
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        linewidths=0.5, linecolor="white",
        annot_kws={"size": max(6, 9 - n // 3)},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap", fontsize=10, fontweight="bold", pad=8)
    ax.tick_params(labelsize=max(6, 9 - n // 4), rotation=45)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout(pad=0.8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def make_categorical_bar_charts(df: pd.DataFrame, categorical_cols: list[str],
                                 top_n: int = 10) -> dict[str, io.BytesIO]:
    """Horizontal bar chart of top N values for each categorical column."""
    charts: dict[str, io.BytesIO] = {}
    for col in categorical_cols:
        vc = df[col].value_counts().head(top_n)
        if vc.empty:
            continue
        fig, ax = plt.subplots(figsize=(3.2, max(1.6, len(vc) * 0.28)))
        bars = ax.barh(vc.index[::-1].astype(str), vc.values[::-1],
                       color=_BLUE, height=0.6, edgecolor="white")
        # Value labels
        for bar in bars:
            w = bar.get_width()
            ax.text(w + max(vc.values) * 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{int(w):,}", va="center", fontsize=6.5, color="#333")
        ax.set_title(f"{col}  (top {min(top_n, len(vc))})", fontsize=9, fontweight="bold", pad=4)
        ax.tick_params(labelsize=7)
        ax.set_xlabel("Count", fontsize=7)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        fig.tight_layout(pad=0.8)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        charts[col] = buf
    return charts


def make_categorical_pie_charts(df: pd.DataFrame, categorical_cols: list[str],
                                  top_n: int = 7) -> dict[str, io.BytesIO]:
    """Pie chart of value distribution (top N + Other) for categorical columns."""
    charts: dict[str, io.BytesIO] = {}
    for col in categorical_cols:
        vc = df[col].value_counts()
        if vc.empty or vc.nunique() <= 1:
            continue
        top = vc.head(top_n)
        other_count = vc.iloc[top_n:].sum()
        if other_count > 0:
            other = pd.Series({"Other": other_count})
            top = pd.concat([top, other])
        fig, ax = plt.subplots(figsize=(3.0, 2.4))
        wedges, texts, autotexts = ax.pie(
            top.values, labels=None,
            autopct=lambda p: f"{p:.1f}%" if p >= 3 else "",
            colors=_COLORS[:len(top)],
            startangle=140, pctdistance=0.78,
            wedgeprops=dict(edgecolor="white", linewidth=1.2),
        )
        for at in autotexts:
            at.set_fontsize(6.5)
        ax.legend(top.index.astype(str), loc="lower center",
                  bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=6.5,
                  frameon=False)
        ax.set_title(col, fontsize=9, fontweight="bold", pad=4)
        fig.tight_layout(pad=0.8)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        charts[col] = buf
    return charts


# ── Main analysis entry point ─────────────────────────────────────────────────

def analyze(
    df: pd.DataFrame,
    filename: str,
    col_type_overrides: dict[str, str] | None = None,
) -> tuple[
    DatasetOverview,
    list[ColumnStats],
    list[dict],
    dict,   # viz_charts: named chart buffers for web app + PDF
]:
    """
    col_type_overrides: optional {col_name: type_label} dict from the user review step.
    Columns marked TYPE_SKIP are excluded from analysis entirely.
    If None, types are auto-detected.
    """
    if col_type_overrides:
        # Apply user overrides — skip columns marked Skip
        numeric_cols     = [c for c, t in col_type_overrides.items() if t == TYPE_NUMERIC]
        categorical_cols = [c for c, t in col_type_overrides.items() if t == TYPE_CATEGORICAL]
        datetime_cols    = [c for c, t in col_type_overrides.items() if t == TYPE_DATETIME]
        # Cast any numeric-overridden cols that are still object dtype
        for col in numeric_cols:
            if not pd.api.types.is_numeric_dtype(df[col]):
                df[col] = pd.to_numeric(df[col], errors="coerce")
        # Cast any datetime-overridden cols
        for col in datetime_cols:
            if not pd.api.types.is_datetime64_any_dtype(df[col]):
                df[col] = pd.to_datetime(df[col], errors="coerce")
    else:
        numeric_cols, categorical_cols, datetime_cols = _detect_col_types(df)

    overview = DatasetOverview(
        filename=filename,
        rows=len(df),
        columns=len(df.columns),
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        datetime_cols=datetime_cols,
        missing_cells=int(df.isnull().sum().sum()),
        duplicate_rows=int(df.duplicated().sum()),
    )

    col_stats: list[ColumnStats] = []

    for col in numeric_cols:
        s = df[col].dropna()
        col_stats.append(ColumnStats(
            name=col, dtype="numeric",
            count=int(s.count()),
            missing=int(df[col].isnull().sum()),
            missing_pct=_r(df[col].isnull().mean() * 100, 2),
            mean=_r(s.mean()), median=_r(s.median()), std=_r(s.std()),
            min=_r(s.min()), max=_r(s.max()),
            q25=_r(s.quantile(0.25)), q75=_r(s.quantile(0.75)),
            skewness=_r(scipy_stats.skew(s)),
            kurtosis=_r(scipy_stats.kurtosis(s)),
            outlier_count=_iqr_outliers(s),
        ))

    for col in categorical_cols:
        s = df[col]
        vc = s.value_counts()
        col_stats.append(ColumnStats(
            name=col, dtype="categorical",
            count=int(s.count()),
            missing=int(s.isnull().sum()),
            missing_pct=_r(s.isnull().mean() * 100, 2),
            unique_count=int(s.nunique()),
            top_value=str(vc.index[0]) if len(vc) > 0 else None,
            top_freq=int(vc.iloc[0]) if len(vc) > 0 else None,
        ))

    for col in datetime_cols:
        s = df[col]
        col_stats.append(ColumnStats(
            name=col, dtype="datetime",
            count=int(s.count()),
            missing=int(s.isnull().sum()),
            missing_pct=_r(s.isnull().mean() * 100, 2),
        ))

    # Top correlated pairs
    correlation_pairs: list[dict] = []
    if len(numeric_cols) >= 2:
        corr_matrix = df[numeric_cols].corr()
        pairs = (
            corr_matrix
            .where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            .stack().reset_index()
        )
        pairs.columns = ["col_a", "col_b", "correlation"]
        pairs["abs_corr"] = pairs["correlation"].abs()
        for _, row in pairs.nlargest(10, "abs_corr").iterrows():
            correlation_pairs.append({
                "col_a": row["col_a"],
                "col_b": row["col_b"],
                "correlation": _r(row["correlation"]),
            })

    # ── Generate all visualisation charts ─────────────────────────────────────
    viz_charts: dict = {
        "distributions":  make_distribution_plots(df, numeric_cols),
        "box_plots":      make_box_plots(df, numeric_cols),
        "corr_heatmap":   make_correlation_heatmap(df, numeric_cols),
        "cat_bar":        make_categorical_bar_charts(df, categorical_cols),
        "cat_pie":        make_categorical_pie_charts(df, categorical_cols),
        # Multi-variable charts (auto-selected for PDF)
        "multivar":       make_auto_multivar_charts(
                              df, numeric_cols, categorical_cols,
                              datetime_cols, correlation_pairs,
                          ),
    }

    return overview, col_stats, correlation_pairs, viz_charts


# ══════════════════════════════════════════════════════════════════════════════
# MULTI-VARIABLE CHART FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def make_scatter_with_trendline(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: str | None = None,
) -> io.BytesIO:
    """
    Scatter plot of x_col vs y_col with OLS regression line.
    Optionally colour points by a categorical column.
    Returns a BytesIO PNG buffer.
    """
    data = df[[x_col, y_col] + ([color_col] if color_col else [])].dropna()
    fig, ax = plt.subplots(figsize=(5.0, 3.4))

    if color_col and color_col in data.columns:
        groups = data[color_col].astype(str).unique()
        for i, grp in enumerate(groups[:8]):
            mask = data[color_col].astype(str) == grp
            ax.scatter(data.loc[mask, x_col], data.loc[mask, y_col],
                       color=_COLORS[i % len(_COLORS)], alpha=0.55,
                       s=18, label=str(grp), zorder=3)
        ax.legend(fontsize=6.5, title=color_col, title_fontsize=7,
                  loc="upper left", framealpha=0.7)
    else:
        ax.scatter(data[x_col], data[y_col], color=_BLUE,
                   alpha=0.45, s=18, zorder=3)

    # OLS trend line
    if len(data) >= 3:
        m, b, r, p, _ = scipy_stats.linregress(data[x_col], data[y_col])
        x_line = np.linspace(float(data[x_col].min()), float(data[x_col].max()), 200)
        ax.plot(x_line, m * x_line + b, color=_ACCENT, linewidth=1.8,
                label=f"Trend  r={r:.2f}  p={p:.3f}")
        ax.legend(fontsize=6.5, loc="upper left", framealpha=0.7)

    ax.set_xlabel(x_col, fontsize=8)
    ax.set_ylabel(y_col, fontsize=8)
    ax.set_title(f"{y_col}  vs  {x_col}", fontsize=9, fontweight="bold", pad=5)
    ax.tick_params(labelsize=7)
    fig.tight_layout(pad=0.8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def make_pairplot(df: pd.DataFrame, numeric_cols: list[str],
                  max_cols: int = 5) -> io.BytesIO | None:
    """
    Scatter plot matrix for the top N numeric columns (by variance).
    Diagonal shows KDE. Returns a BytesIO PNG buffer.
    """
    cols = numeric_cols[:max_cols]
    if len(cols) < 2:
        return None
    # Pick highest-variance columns if more than max_cols
    if len(numeric_cols) > max_cols:
        variances = df[numeric_cols].var().nlargest(max_cols)
        cols = variances.index.tolist()

    sub = df[cols].dropna()
    n = len(cols)
    fig, axes = plt.subplots(n, n, figsize=(n * 1.8, n * 1.8))

    for i, col_y in enumerate(cols):
        for j, col_x in enumerate(cols):
            ax = axes[i][j]
            if i == j:
                # Diagonal — KDE
                s = sub[col_x]
                ax.hist(s, bins=20, color=_BLUE, alpha=0.5, density=True)
                kde_x = np.linspace(float(s.min()), float(s.max()), 200)
                kde = scipy_stats.gaussian_kde(s)
                ax.plot(kde_x, kde(kde_x), color=_ACCENT, linewidth=1.2)
            else:
                ax.scatter(sub[col_x], sub[col_y], alpha=0.3,
                           s=6, color=_BLUE, rasterized=True)
                # Mini trend line
                if len(sub) >= 3:
                    try:
                        m, b, _, _, _ = scipy_stats.linregress(sub[col_x], sub[col_y])
                        xl = np.linspace(float(sub[col_x].min()),
                                         float(sub[col_x].max()), 100)
                        ax.plot(xl, m * xl + b, color=_ACCENT,
                                linewidth=0.9, alpha=0.8)
                    except Exception:
                        pass
            # Labels only on edges
            if i == n - 1:
                ax.set_xlabel(col_x, fontsize=6)
            else:
                ax.set_xlabel("")
                ax.set_xticklabels([])
            if j == 0:
                ax.set_ylabel(col_y, fontsize=6)
            else:
                ax.set_ylabel("")
                ax.set_yticklabels([])
            ax.tick_params(labelsize=5)

    fig.suptitle("Scatter Plot Matrix", fontsize=10, fontweight="bold", y=1.01)
    fig.tight_layout(pad=0.4)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def make_time_series(
    df: pd.DataFrame,
    datetime_col: str,
    value_cols: list[str],
    max_series: int = 4,
) -> io.BytesIO | None:
    """
    Line chart of one or more numeric columns over a datetime column.
    Returns a BytesIO PNG buffer, or None if data is empty.
    """
    cols_to_plot = value_cols[:max_series]
    if not cols_to_plot:
        return None

    data = df[[datetime_col] + cols_to_plot].copy()
    data[datetime_col] = pd.to_datetime(data[datetime_col], errors="coerce")
    data = data.dropna(subset=[datetime_col]).sort_values(datetime_col)
    if data.empty:
        return None

    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    for i, col in enumerate(cols_to_plot):
        series = data[[datetime_col, col]].dropna()
        ax.plot(series[datetime_col], series[col],
                color=_COLORS[i % len(_COLORS)], linewidth=1.4,
                label=col, alpha=0.85)

    ax.set_xlabel(datetime_col, fontsize=8)
    ax.set_ylabel("Value", fontsize=8)
    ax.set_title("Time Series Trend", fontsize=9, fontweight="bold", pad=5)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, loc="upper left", framealpha=0.7)
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout(pad=0.8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def make_grouped_bar(
    df: pd.DataFrame,
    numeric_col: str,
    group_col: str,
    top_n: int = 10,
    agg: str = "mean",
) -> io.BytesIO | None:
    """
    Horizontal bar chart of aggregated numeric_col grouped by group_col.
    agg can be 'mean', 'median', 'sum', 'count'.
    Returns a BytesIO PNG buffer.
    """
    agg_fn = {"mean": "mean", "median": "median",
               "sum": "sum", "count": "count"}.get(agg, "mean")
    grouped = (
        df.groupby(group_col)[numeric_col]
        .agg(agg_fn)
        .dropna()
        .sort_values(ascending=False)
        .head(top_n)
    )
    if grouped.empty:
        return None

    fig, ax = plt.subplots(figsize=(4.5, max(1.8, len(grouped) * 0.32)))
    bars = ax.barh(grouped.index[::-1].astype(str), grouped.values[::-1],
                   color=_BLUE, height=0.6, edgecolor="white")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + abs(grouped.values.max()) * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{w:,.2f}", va="center", fontsize=6.5, color="#333")
    ax.set_title(f"{agg.capitalize()} of {numeric_col}  by  {group_col}",
                 fontsize=9, fontweight="bold", pad=4)
    ax.set_xlabel(f"{agg.capitalize()} {numeric_col}", fontsize=7)
    ax.tick_params(labelsize=7)
    fig.tight_layout(pad=0.8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def make_auto_multivar_charts(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    datetime_cols: list[str],
    correlation_pairs: list[dict],
    max_scatter: int = 4,
) -> dict:
    """
    Auto-generate the most informative multi-variable charts for the PDF.
    Returns a dict of named buffers.
    """
    charts: dict = {}

    # Pairplot
    pairplot_buf = make_pairplot(df, numeric_cols)
    if pairplot_buf:
        charts["pairplot"] = pairplot_buf

    # Top correlated scatter plots (highest |r| pairs)
    scatter_bufs: dict[str, io.BytesIO] = {}
    for pair in correlation_pairs[:max_scatter]:
        key = f"{pair['col_a']} vs {pair['col_b']}"
        scatter_bufs[key] = make_scatter_with_trendline(
            df, pair["col_a"], pair["col_b"]
        )
    if scatter_bufs:
        charts["scatter_plots"] = scatter_bufs

    # Time series — first datetime col × top 3 numeric cols by variance
    if datetime_cols and numeric_cols:
        top_numeric = (
            df[numeric_cols].var()
            .nlargest(3).index.tolist()
        )
        ts_buf = make_time_series(df, datetime_cols[0], top_numeric)
        if ts_buf:
            charts["time_series"] = ts_buf

    # Grouped bar — top correlation pair broken down by first categorical col
    if categorical_cols and numeric_cols:
        gb_buf = make_grouped_bar(df, numeric_cols[0], categorical_cols[0])
        if gb_buf:
            charts["grouped_bar"] = gb_buf

    return charts