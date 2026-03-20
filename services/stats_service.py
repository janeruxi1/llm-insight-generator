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

def make_faceted_bar(
    df: pd.DataFrame,
    numeric_col: str,
    group_col: str,
    facet_col: str | None = None,
    top_n: int = 10,
    agg: str = "mean",
) -> io.BytesIO | None:
    """
    If facet_col is None: single grouped bar chart (same as before).
    If facet_col is set: one subplot per unique value of facet_col,
    each showing group_col on X axis and aggregated numeric_col on Y.
    Colours are consistent across facets.
    """
    agg_fn = {"mean": "mean", "median": "median",
               "sum": "sum", "count": "count"}.get(agg, "mean")

    if facet_col is None:
        # ── Single chart (original behaviour) ────────────────────────────────
        grouped = (
            df.groupby(group_col)[numeric_col]
            .agg(agg_fn).dropna()
            .sort_values(ascending=False)
            .head(top_n)
        )
        if grouped.empty:
            return None
        fig, ax = plt.subplots(figsize=(5.0, max(2.0, len(grouped) * 0.38)))
        x = range(len(grouped))
        bars = ax.bar(list(grouped.index.astype(str)), grouped.values,
                      color=_BLUE, edgecolor="white", width=0.6)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + grouped.values.max() * 0.01,
                    f"{h:,.1f}", ha="center", va="bottom", fontsize=6.5)
        ax.set_title(f"{agg.capitalize()} of {numeric_col} by {group_col}",
                     fontsize=9, fontweight="bold", pad=5)
        ax.set_xlabel(group_col, fontsize=8)
        ax.set_ylabel(f"{agg.capitalize()} {numeric_col}", fontsize=8)
        ax.tick_params(axis="x", labelsize=7, rotation=30)
        ax.tick_params(axis="y", labelsize=7)
        fig.tight_layout(pad=0.8)

    else:
        # ── Faceted chart — one subplot per facet value ───────────────────────
        facet_vals = df[facet_col].dropna().unique()
        # Limit to top_n most frequent facet values to avoid huge grids
        top_facets = (
            df[facet_col].value_counts()
            .head(top_n).index.tolist()
        )
        facet_vals = [v for v in facet_vals if v in top_facets]
        if not facet_vals:
            return None

        # Consistent colour map across facets
        all_groups = df[group_col].dropna().unique()
        color_map  = {g: _COLORS[i % len(_COLORS)]
                      for i, g in enumerate(all_groups)}

        n_facets = len(facet_vals)
        n_cols   = min(2, n_facets)
        n_rows   = (n_facets + n_cols - 1) // n_cols
        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(n_cols * 4.2, n_rows * 3.0),
            squeeze=False,
        )

        for idx, fval in enumerate(facet_vals):
            ax  = axes[idx // n_cols][idx % n_cols]
            sub = df[df[facet_col] == fval]
            grouped = (
                sub.groupby(group_col)[numeric_col]
                .agg(agg_fn).dropna()
                .sort_values(ascending=False)
                .head(top_n)
            )
            if grouped.empty:
                ax.axis("off")
                continue

            bar_colors = [color_map.get(g, _BLUE)
                          for g in grouped.index.astype(str)]
            bars = ax.bar(grouped.index.astype(str), grouped.values,
                          color=bar_colors, edgecolor="white", width=0.6)
            for bar in bars:
                h = bar.get_height()
                if grouped.values.max() > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            h + grouped.values.max() * 0.02,
                            f"{h:,.1f}", ha="center", va="bottom", fontsize=6)
            ax.set_title(f"{facet_col} = {fval}", fontsize=8,
                         fontweight="bold", pad=3)
            ax.set_xlabel(group_col, fontsize=7)
            ax.set_ylabel(f"{agg.capitalize()} {numeric_col}", fontsize=7)
            ax.tick_params(axis="x", labelsize=6, rotation=30)
            ax.tick_params(axis="y", labelsize=6)

        # Hide any unused subplots
        for idx in range(n_facets, n_rows * n_cols):
            axes[idx // n_cols][idx % n_cols].axis("off")

        # Shared legend
        from matplotlib.patches import Patch
        legend_handles = [
            Patch(facecolor=color_map[g], label=str(g))
            for g in list(all_groups)[:8]
        ]
        fig.legend(handles=legend_handles, title=group_col,
                   loc="lower center", ncol=min(4, len(legend_handles)),
                   fontsize=7, title_fontsize=8,
                   bbox_to_anchor=(0.5, -0.02), frameon=False)

        fig.suptitle(
            f"{agg.capitalize()} of {numeric_col}  |  "
            f"X: {group_col}  |  Facet: {facet_col}",
            fontsize=9, fontweight="bold", y=1.01,
        )
        fig.tight_layout(pad=0.8)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf

def make_grouped_bar_side_by_side(
    df: pd.DataFrame,
    numeric_col: str,
    x_col: str,
    group_col: str,
    top_n_x: int = 20,
    agg: str = "sum",
) -> io.BytesIO | None:
    """
    Grouped bar chart with multiple bars side by side per X category.
    x_col:     column shown on X axis (e.g. COUNTY_STATE)
    group_col: column used to split bars within each X group (e.g. Year)
    numeric_col: the value being aggregated (e.g. Risk Count)
    """
    agg_fn = {"mean": "mean", "median": "median",
               "sum": "sum", "count": "count"}.get(agg, "sum")

    # Limit X axis to top N by total value
    top_x = (
        df.groupby(x_col)[numeric_col]
        .agg(agg_fn)
        .nlargest(top_n_x)
        .index.tolist()
    )
    data = df[df[x_col].isin(top_x)].copy()

    # Pivot: rows = x_col, columns = group_col, values = aggregated numeric
    pivot = (
        data.groupby([x_col, group_col])[numeric_col]
        .agg(agg_fn)
        .unstack(fill_value=0)
    )
    # Sort by total descending
    pivot = pivot.loc[pivot.sum(axis=1).sort_values(ascending=False).index]

    if pivot.empty:
        return None

    n_groups   = len(pivot.index)
    n_bars     = len(pivot.columns)
    bar_width  = 0.8 / n_bars
    x          = np.arange(n_groups)

    fig_w = max(10, n_groups * 0.55)
    fig, ax = plt.subplots(figsize=(fig_w, 5.0))

    for i, col_val in enumerate(pivot.columns):
        offset = (i - n_bars / 2 + 0.5) * bar_width
        bars = ax.bar(
            x + offset,
            pivot[col_val].values,
            width=bar_width * 0.92,
            label=str(col_val),
            color=_COLORS[i % len(_COLORS)],
            edgecolor="white",
            linewidth=0.4,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [str(v) for v in pivot.index],
        rotation=45, ha="right", fontsize=7,
    )
    ax.set_ylabel(f"{agg.capitalize()} of {numeric_col}", fontsize=8)
    ax.set_xlabel(x_col, fontsize=8)
    ax.set_title(
        f"{agg.capitalize()} of {numeric_col} by Top {top_n_x} {x_col} and {group_col}",
        fontsize=9, fontweight="bold", pad=6,
    )
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(title=group_col, fontsize=7, title_fontsize=8,
              loc="upper right", framealpha=0.8)
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{int(v):,}")
    )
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


# ══════════════════════════════════════════════════════════════════════════════
# ADVANCED ANALYSIS FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def make_anomaly_detection(
    df: pd.DataFrame,
    numeric_cols: list[str],
    contamination: float = 0.05,
) -> tuple[pd.DataFrame, io.BytesIO | None]:
    """
    Isolation Forest anomaly detection on numeric columns.
    Returns (scored_df, chart_buf).
    scored_df has columns: original data + 'anomaly_score' + 'is_anomaly'.
    """
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler

    if len(numeric_cols) < 1 or len(df) < 20:
        return pd.DataFrame(), None

    cols = [c for c in numeric_cols if c in df.columns]
    data = df[cols].dropna()
    if data.empty or len(data) < 20:
        return pd.DataFrame(), None

    scaler = StandardScaler()
    X = scaler.fit_transform(data)

    iso = IsolationForest(
        contamination=contamination,
        random_state=42,
        n_estimators=100,
    )
    preds   = iso.fit_predict(X)
    scores  = iso.score_samples(X)  # more negative = more anomalous

    result_df = data.copy()
    result_df["anomaly_score"] = scores
    result_df["is_anomaly"]    = preds == -1

    n_anomalies = int(result_df["is_anomaly"].sum())

    # ── Chart: anomaly score distribution ────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))

    # Left: score histogram
    ax = axes[0]
    normal  = result_df.loc[~result_df["is_anomaly"], "anomaly_score"]
    anomaly = result_df.loc[ result_df["is_anomaly"], "anomaly_score"]
    ax.hist(normal,  bins=30, color=_BLUE,   alpha=0.7, label="Normal",  density=True)
    ax.hist(anomaly, bins=15, color=_ACCENT, alpha=0.8, label="Anomaly", density=True)
    ax.set_title("Anomaly Score Distribution", fontsize=9, fontweight="bold")
    ax.set_xlabel("Isolation Forest Score", fontsize=7)
    ax.legend(fontsize=7)
    ax.tick_params(labelsize=7)

    # Right: scatter of top 2 numeric cols coloured by anomaly flag
    ax2 = axes[1]
    if len(cols) >= 2:
        ax2.scatter(result_df.loc[~result_df["is_anomaly"], cols[0]],
                    result_df.loc[~result_df["is_anomaly"], cols[1]],
                    color=_BLUE, alpha=0.35, s=12, label="Normal", zorder=2)
        ax2.scatter(result_df.loc[ result_df["is_anomaly"], cols[0]],
                    result_df.loc[ result_df["is_anomaly"], cols[1]],
                    color=_ACCENT, alpha=0.85, s=22, marker="x",
                    linewidths=1.2, label=f"Anomaly (n={n_anomalies})", zorder=3)
        ax2.set_xlabel(cols[0], fontsize=7)
        ax2.set_ylabel(cols[1], fontsize=7)
        ax2.set_title(f"{cols[0]}  vs  {cols[1]}", fontsize=9, fontweight="bold")
        ax2.legend(fontsize=7)
        ax2.tick_params(labelsize=7)
    else:
        ax2.axis("off")

    fig.suptitle(f"Anomaly Detection  ({n_anomalies} flagged of {len(result_df)})",
                 fontsize=10, fontweight="bold")
    fig.tight_layout(pad=0.8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return result_df, buf


def make_trend_decomposition(
    df: pd.DataFrame,
    datetime_col: str,
    value_col: str,
    period: int | None = None,
) -> tuple[object | None, io.BytesIO | None]:
    """
    STL decomposition of a time series into trend + seasonal + residual.
    Returns (decomposition_result, chart_buf).
    period is auto-detected if None (monthly=12, weekly=52, daily=365).
    """
    from statsmodels.tsa.seasonal import STL

    data = df[[datetime_col, value_col]].copy()
    data[datetime_col] = pd.to_datetime(data[datetime_col], errors="coerce")
    data = data.dropna().sort_values(datetime_col).set_index(datetime_col)
    data = data[value_col].astype(float)

    if len(data) < 14:
        return None, None

    # Auto-detect period from datetime index
    if period is None:
        if hasattr(data.index, "freq") and data.index.freq:
            freq = data.index.freq.name
            if "M" in freq:   period = 12
            elif "W" in freq: period = 52
            elif "D" in freq: period = 7
            else:             period = 12
        else:
            inferred = pd.infer_freq(data.index)
            if inferred and "M" in inferred:   period = 12
            elif inferred and "W" in inferred: period = 52
            elif inferred and "D" in inferred: period = 7
            else:                              period = min(12, len(data) // 2)

    period = max(2, min(period, len(data) // 2))

    try:
        stl  = STL(data, period=period, robust=True)
        res  = stl.fit()
    except Exception:
        return None, None

    fig, axes = plt.subplots(4, 1, figsize=(6.5, 6.0), sharex=True)
    components = [
        (data,             "Observed",   _BLUE),
        (res.trend,        "Trend",      "#2a9d8f"),
        (res.seasonal,     "Seasonal",   "#e9c46a"),
        (res.resid,        "Residual",   _ACCENT),
    ]
    for ax, (series, label, color) in zip(axes, components):
        ax.plot(series.index, series.values, color=color, linewidth=1.3)
        ax.set_ylabel(label, fontsize=7)
        ax.tick_params(labelsize=6)
        ax.grid(True, alpha=0.25)
        if label == "Residual":
            ax.axhline(0, color="black", linewidth=0.6, linestyle="--")

    axes[0].set_title(f"STL Decomposition — {value_col}", fontsize=9,
                      fontweight="bold", pad=4)
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout(pad=0.6)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return res, buf


def make_cluster_analysis(
    df: pd.DataFrame,
    numeric_cols: list[str],
    n_clusters: int | None = None,
    max_k: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame, io.BytesIO | None]:
    """
    K-Means clustering on numeric columns.
    Auto-selects K via elbow method if n_clusters is None.
    Returns (df_with_cluster, cluster_profile_df, chart_buf).
    """
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    cols = [c for c in numeric_cols if c in df.columns]
    data = df[cols].dropna()
    if len(data) < 10 or len(cols) < 2:
        return pd.DataFrame(), pd.DataFrame(), None

    scaler = StandardScaler()
    X = scaler.fit_transform(data)

    # Auto-select K via elbow (inertia drop)
    if n_clusters is None:
        k_range = range(2, min(max_k + 1, len(data) // 5 + 2))
        inertias = []
        for k in k_range:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            km.fit(X)
            inertias.append(km.inertia_)
        # Pick elbow: largest second-derivative
        if len(inertias) >= 3:
            diffs2 = np.diff(np.diff(inertias))
            n_clusters = list(k_range)[int(np.argmax(diffs2)) + 1]
        else:
            n_clusters = 2

    km_final = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels   = km_final.fit_predict(X)

    df_result = data.copy()
    df_result["cluster"] = labels

    # Cluster profile: mean of each numeric col per cluster + size
    profile = df_result.groupby("cluster")[cols].mean().round(3)
    profile.insert(0, "size", df_result.groupby("cluster").size())
    profile.index = [f"Cluster {i}" for i in profile.index]

    # ── Chart: PCA 2D scatter coloured by cluster ─────────────────────────────
    pca   = PCA(n_components=2, random_state=42)
    X_2d  = pca.fit_transform(X)
    var_explained = pca.explained_variance_ratio_

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))

    # Left: PCA scatter
    ax = axes[0]
    for i in range(n_clusters):
        mask = labels == i
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   color=_COLORS[i % len(_COLORS)], alpha=0.55,
                   s=15, label=f"Cluster {i}  (n={mask.sum()})")
    ax.set_xlabel(f"PC1 ({var_explained[0]*100:.1f}%)", fontsize=7)
    ax.set_ylabel(f"PC2 ({var_explained[1]*100:.1f}%)", fontsize=7)
    ax.set_title(f"K-Means Clusters  (k={n_clusters})", fontsize=9, fontweight="bold")
    ax.legend(fontsize=6.5, framealpha=0.7)
    ax.tick_params(labelsize=6)

    # Right: cluster size bar
    ax2 = axes[1]
    sizes  = [int((labels == i).sum()) for i in range(n_clusters)]
    clabels = [f"Cluster {i}" for i in range(n_clusters)]
    ax2.bar(clabels, sizes, color=_COLORS[:n_clusters], edgecolor="white")
    for j, v in enumerate(sizes):
        ax2.text(j, v + max(sizes)*0.01, str(v), ha="center",
                 fontsize=7.5, fontweight="bold")
    ax2.set_title("Cluster Sizes", fontsize=9, fontweight="bold")
    ax2.tick_params(labelsize=7)
    ax2.set_ylabel("Count", fontsize=7)

    fig.suptitle("Cluster Analysis", fontsize=10, fontweight="bold")
    fig.tight_layout(pad=0.8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return df_result, profile, buf


def make_feature_importance(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    task: str = "auto",
) -> tuple[pd.DataFrame, io.BytesIO | None]:
    """
    Random Forest feature importance for a chosen target column.
    task = 'auto' detects regression vs classification from target dtype.
    Returns (importance_df, chart_buf).
    """
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.preprocessing import LabelEncoder

    cols = [c for c in feature_cols if c in df.columns and c != target_col]
    if not cols or target_col not in df.columns:
        return pd.DataFrame(), None

    data = df[cols + [target_col]].dropna()
    if len(data) < 20:
        return pd.DataFrame(), None

    X = data[cols].copy()
    y = data[target_col].copy()

    # Encode any categorical features
    for col in X.select_dtypes(include="object").columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

    # Detect task
    if task == "auto":
        task = "classification" if (
            y.dtype == object or y.nunique() <= 15
        ) else "regression"

    if task == "classification":
        le_y = LabelEncoder()
        y    = le_y.fit_transform(y.astype(str))
        rf   = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    else:
        rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)

    rf.fit(X, y)
    importances = pd.DataFrame({
        "feature":    cols,
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=False)

    # ── Chart ─────────────────────────────────────────────────────────────────
    top = importances.head(15)
    fig, ax = plt.subplots(figsize=(5.0, max(2.5, len(top) * 0.32)))
    colors_bar = [_BLUE if i < 3 else "#7a90c0" for i in range(len(top))]
    bars = ax.barh(top["feature"][::-1], top["importance"][::-1],
                   color=colors_bar[::-1], height=0.6, edgecolor="white")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{w:.3f}", va="center", fontsize=6.5)
    ax.set_xlabel("Importance (Gini / MSE reduction)", fontsize=7)
    ax.set_title(f"Feature Importance  →  {target_col}  [{task}]",
                 fontsize=9, fontweight="bold", pad=5)
    ax.tick_params(labelsize=7)
    fig.tight_layout(pad=0.8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return importances, buf