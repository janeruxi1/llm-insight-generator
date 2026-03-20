"""
stats_service.py – Lightweight stats + 3 interactive chart functions.
Charts: line (time series), scatter (with trend), box plot (by group).
All deeper analysis is handled by the LLM via ai_service.py.
"""
import io
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import numpy as np
from scipy import stats as scipy_stats
from models.schemas import ColumnStats, DatasetOverview

warnings.filterwarnings("ignore")

# ── Palette ───────────────────────────────────────────────────────────────────
_BLUE   = "#2e4a8f"
_ACCENT = "#e85d26"
_TEAL   = "#2a9d8f"
_COLORS = ["#2e4a8f", "#e85d26", "#3a7ca5", "#f4a261", "#2a9d8f",
           "#e76f51", "#457b9d", "#e9c46a", "#264653", "#a8dadc"]

# ── Type labels ───────────────────────────────────────────────────────────────
TYPE_NUMERIC     = "Numeric"
TYPE_CATEGORICAL = "Categorical"
TYPE_DATETIME    = "Datetime"
TYPE_SKIP        = "Skip"
ALL_TYPES        = [TYPE_NUMERIC, TYPE_CATEGORICAL, TYPE_DATETIME, TYPE_SKIP]


# ── Helpers ───────────────────────────────────────────────────────────────────
def _r(value: object, decimals: int = 4) -> float:
    return float(round(float(value), decimals))  # type: ignore[arg-type]


def _iqr_outliers(s: pd.Series) -> int:  # type: ignore[type-arg]
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())


def _buf(fig: plt.Figure) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


# ── Type detection ────────────────────────────────────────────────────────────
def detect_column_types(df: pd.DataFrame) -> dict[str, str]:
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


def _split_types(col_types: dict[str, str]) -> tuple[list, list, list]:
    return (
        [c for c, t in col_types.items() if t == TYPE_NUMERIC],
        [c for c, t in col_types.items() if t == TYPE_CATEGORICAL],
        [c for c, t in col_types.items() if t == TYPE_DATETIME],
    )


# ══════════════════════════════════════════════════════════════════════════════
# CHART 1 — Line Chart (Trends over time)
# ══════════════════════════════════════════════════════════════════════════════
def make_line_chart(
    df: pd.DataFrame,
    x_col: str,
    y_cols: list[str],
    group_col: str | None = None,
    agg: str = "sum",
) -> io.BytesIO | None:
    """
    Line chart of one or more numeric columns over an X axis (date or category).
    Optional group_col splits into separate lines per group value.
    agg controls how values are aggregated when grouping.
    """
    if not y_cols:
        return None
    agg_fn = {"sum": "sum", "mean": "mean",
               "median": "median", "count": "count"}.get(agg, "sum")
    try:
        fig, ax = plt.subplots(figsize=(7.0, 4.0))

        if group_col:
            # One line per group value
            groups = df[group_col].dropna().unique()
            for i, grp in enumerate(sorted(groups)[:10]):
                sub = df[df[group_col] == grp].copy()
                sub[x_col] = pd.to_datetime(sub[x_col], errors="coerce") \
                    if pd.api.types.is_datetime64_any_dtype(df[x_col]) \
                    else sub[x_col]
                agg_data = sub.groupby(x_col)[y_cols[0]].agg(agg_fn).sort_index()
                ax.plot(agg_data.index.astype(str), agg_data.values,
                        color=_COLORS[i % len(_COLORS)], linewidth=1.8,
                        marker="o", markersize=3, label=str(grp))
            ax.legend(title=group_col, fontsize=7, title_fontsize=8,
                      loc="upper left", framealpha=0.7)
        else:
            # One line per y column
            data = df.copy()
            data[x_col] = pd.to_datetime(data[x_col], errors="coerce") \
                if pd.api.types.is_datetime64_any_dtype(df[x_col]) \
                else data[x_col]
            for i, col in enumerate(y_cols[:6]):
                agg_data = data.groupby(x_col)[col].agg(agg_fn).sort_index()
                ax.plot(agg_data.index.astype(str), agg_data.values,
                        color=_COLORS[i % len(_COLORS)], linewidth=1.8,
                        marker="o", markersize=3, label=col)
            if len(y_cols) > 1:
                ax.legend(fontsize=7, framealpha=0.7)

        ax.set_xlabel(x_col, fontsize=9)
        ax.set_ylabel(f"{agg.capitalize()} of {', '.join(y_cols[:2])}", fontsize=9)
        ax.set_title(
            f"Trend: {', '.join(y_cols[:2])} over {x_col}"
            + (f" by {group_col}" if group_col else ""),
            fontsize=10, fontweight="bold", pad=6,
        )
        ax.tick_params(labelsize=7)
        plt.xticks(rotation=45, ha="right")
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
        )
        ax.grid(True, alpha=0.2, linestyle="--")
        fig.tight_layout(pad=0.8)
        return _buf(fig)
    except Exception:
        plt.close("all")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# CHART 2 — Scatter Plot (relationship between two numeric columns)
# ══════════════════════════════════════════════════════════════════════════════
def make_scatter_plot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: str | None = None,
    sample_n: int = 20_000,
) -> io.BytesIO | None:
    """
    Scatter plot with OLS trend line showing r and p values.
    Optional colour-by categorical column.
    Capped at sample_n rows for performance.
    """
    try:
        cols = [x_col, y_col] + ([color_col] if color_col else [])
        data = df[cols].dropna()
        if len(data) > sample_n:
            data = data.sample(sample_n, random_state=42)

        fig, ax = plt.subplots(figsize=(6.5, 4.2))

        if color_col:
            groups = data[color_col].astype(str).unique()
            for i, grp in enumerate(sorted(groups)[:10]):
                mask = data[color_col].astype(str) == grp
                ax.scatter(data.loc[mask, x_col], data.loc[mask, y_col],
                           color=_COLORS[i % len(_COLORS)], alpha=0.45,
                           s=14, label=str(grp), zorder=3)
            ax.legend(title=color_col, fontsize=7, title_fontsize=8,
                      loc="upper left", framealpha=0.7)
        else:
            ax.scatter(data[x_col], data[y_col], color=_BLUE,
                       alpha=0.35, s=14, zorder=3)

        # OLS trend line
        if len(data) >= 3:
            try:
                m, b, r, p, _ = scipy_stats.linregress(data[x_col], data[y_col])
                xl = np.linspace(float(data[x_col].min()),
                                 float(data[x_col].max()), 300)
                ax.plot(xl, m * xl + b, color=_ACCENT, linewidth=2.0,
                        label=f"Trend  r={r:.2f}  p={p:.3f}", zorder=4)
                ax.legend(fontsize=7.5, framealpha=0.8)
            except Exception:
                pass

        ax.set_xlabel(x_col, fontsize=9)
        ax.set_ylabel(y_col, fontsize=9)
        ax.set_title(f"{y_col}  vs  {x_col}", fontsize=10,
                     fontweight="bold", pad=6)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.15, linestyle="--")
        if len(data) < df[cols].dropna().__len__():
            ax.set_xlabel(f"{x_col}  (sampled {sample_n:,} rows)", fontsize=9)
        fig.tight_layout(pad=0.8)
        return _buf(fig)
    except Exception:
        plt.close("all")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# CHART 3 — Box Plot (distribution and outliers per group)
# ══════════════════════════════════════════════════════════════════════════════
def make_box_plot(
    df: pd.DataFrame,
    value_col: str,
    group_col: str | None = None,
    top_n: int = 12,
    sample_n: int = 50_000,
) -> io.BytesIO | None:
    """
    Box plot showing distribution, IQR, and outliers.
    Optional group_col creates one box per group (top N by median).
    """
    try:
        data = df.dropna(subset=[value_col])
        if len(data) > sample_n:
            data = data.sample(sample_n, random_state=42)

        fig, ax = plt.subplots(figsize=(7.0, 4.0))

        if group_col and group_col in data.columns:
            # Top N groups by median value
            top_groups = (
                data.groupby(group_col)[value_col].median()
                .nlargest(top_n).index.tolist()
            )
            plot_data  = [
                data.loc[data[group_col] == grp, value_col].dropna().values
                for grp in top_groups
            ]
            bp = ax.boxplot(
                plot_data, patch_artist=True,
                flierprops=dict(marker="o", markersize=2.5,
                                markerfacecolor=_ACCENT, alpha=0.4,
                                linestyle="none"),
                medianprops=dict(color=_ACCENT, linewidth=2),
                boxprops=dict(facecolor=_BLUE, alpha=0.25, color=_BLUE),
                whiskerprops=dict(color=_BLUE, linewidth=1.2),
                capprops=dict(color=_BLUE, linewidth=1.2),
            )
            ax.set_xticks(range(1, len(top_groups) + 1))
            ax.set_xticklabels([str(g) for g in top_groups],
                               rotation=40, ha="right", fontsize=7)
            ax.set_xlabel(group_col, fontsize=9)
            ax.set_title(
                f"Distribution of {value_col}  by  {group_col}  "
                f"(top {len(top_groups)} groups by median)",
                fontsize=9, fontweight="bold", pad=6,
            )
        else:
            # Single box for the full column
            bp = ax.boxplot(
                data[value_col].values, patch_artist=True, vert=False,
                flierprops=dict(marker="o", markersize=3,
                                markerfacecolor=_ACCENT, alpha=0.4,
                                linestyle="none"),
                medianprops=dict(color=_ACCENT, linewidth=2),
                boxprops=dict(facecolor=_BLUE, alpha=0.25, color=_BLUE),
                whiskerprops=dict(color=_BLUE, linewidth=1.2),
                capprops=dict(color=_BLUE, linewidth=1.2),
            )
            ax.set_yticks([])
            ax.set_title(f"Distribution of {value_col}",
                         fontsize=10, fontweight="bold", pad=6)

        ax.set_ylabel(value_col, fontsize=9)
        ax.tick_params(labelsize=7)
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
        )
        ax.grid(True, alpha=0.15, axis="y", linestyle="--")
        fig.tight_layout(pad=0.8)
        return _buf(fig)
    except Exception:
        plt.close("all")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# CHART 4 — Bar Chart (categorical vs numeric, with top-N filter)
# ══════════════════════════════════════════════════════════════════════════════
def make_bar_chart(
    df: pd.DataFrame,
    cat_col: str,
    num_col: str,
    agg: str = "sum",
    top_n: int = 20,
    orientation: str = "horizontal",
    color_col: str | None = None,
) -> io.BytesIO | None:
    """
    Bar chart of a numeric column aggregated by a categorical column.

    cat_col:     categorical column for the axis labels
    num_col:     numeric column to aggregate
    agg:         aggregation — sum, mean, median, count
    top_n:       show only the top N categories by aggregated value (0 = all)
    orientation: 'horizontal' (default) or 'vertical'
    color_col:   optional second categorical to stack/group bars by (top 8 values)
    """
    agg_fn = {"sum": "sum", "mean": "mean",
               "median": "median", "count": "count"}.get(agg, "sum")
    try:
        data = df.copy()

        if color_col and color_col in data.columns:
            # Side-by-side grouped bars
            top_colors = (
                data[color_col].value_counts().head(8).index.tolist()
            )
            data = data[data[color_col].isin(top_colors)]
            pivot = (
                data.groupby([cat_col, color_col])[num_col]
                .agg(agg_fn).unstack(fill_value=0)
            )
            # Apply top_n filter by row total
            if top_n and top_n > 0:
                pivot = pivot.loc[
                    pivot.sum(axis=1).nlargest(top_n).index
                ]
            pivot = pivot.sort_values(pivot.columns[0], ascending=True)

            n_rows = len(pivot)
            n_bars = len(pivot.columns)
            bar_h  = 0.8 / n_bars
            y      = np.arange(n_rows)

            fig_h = max(4.0, n_rows * 0.35)
            fig, ax = plt.subplots(figsize=(7.0, fig_h))

            for i, col_val in enumerate(pivot.columns):
                offset = (i - n_bars / 2 + 0.5) * bar_h
                ax.barh(y + offset, pivot[col_val].values,
                        height=bar_h * 0.9,
                        label=str(col_val),
                        color=_COLORS[i % len(_COLORS)],
                        edgecolor="white", linewidth=0.4)

            ax.set_yticks(y)
            ax.set_yticklabels([str(v) for v in pivot.index], fontsize=7)
            ax.legend(title=color_col, fontsize=7, title_fontsize=8,
                      loc="lower right", framealpha=0.8)

        else:
            # Simple single-series bar
            grouped = (
                data.groupby(cat_col)[num_col]
                .agg(agg_fn).dropna()
                .sort_values(ascending=False)
            )
            if top_n and top_n > 0:
                grouped = grouped.head(top_n)
            grouped = grouped.sort_values(ascending=True)  # ascending for readability

            n_rows = len(grouped)
            fig_h  = max(3.0, n_rows * 0.32)

            if orientation == "vertical":
                fig, ax = plt.subplots(figsize=(max(6.0, n_rows * 0.45), 4.5))
                ax.bar(grouped.index.astype(str), grouped.values,
                       color=_BLUE, edgecolor="white", linewidth=0.4)
                ax.set_xticklabels(grouped.index.astype(str),
                                   rotation=40, ha="right", fontsize=7)
                ax.yaxis.set_major_formatter(
                    mticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
                )
            else:
                fig, ax = plt.subplots(figsize=(7.0, fig_h))
                bars = ax.barh(grouped.index.astype(str), grouped.values,
                               color=_BLUE, height=0.65, edgecolor="white")
                # Value labels
                for bar in bars:
                    w = bar.get_width()
                    ax.text(w + abs(grouped.values.max()) * 0.01,
                            bar.get_y() + bar.get_height() / 2,
                            f"{w:,.1f}", va="center", fontsize=6.5, color="#333")
                ax.xaxis.set_major_formatter(
                    mticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
                )

        suffix = f"  (Top {top_n})" if top_n and top_n > 0 else ""
        ax.set_title(
            f"{agg.capitalize()} of {num_col}  by  {cat_col}{suffix}"
            + (f"  grouped by  {color_col}" if color_col else ""),
            fontsize=9, fontweight="bold", pad=6,
        )
        ax.set_xlabel(f"{agg.capitalize()} of {num_col}", fontsize=8)
        ax.set_ylabel(cat_col, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.15, linestyle="--",
                axis="x" if orientation == "horizontal" else "y")
        fig.tight_layout(pad=0.8)
        return _buf(fig)
    except Exception:
        plt.close("all")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT — stats only, no charts
# ══════════════════════════════════════════════════════════════════════════════
def analyze(
    df: pd.DataFrame,
    filename: str,
    col_type_overrides: dict[str, str] | None = None,
) -> tuple[DatasetOverview, list[ColumnStats], list[dict]]:
    """
    Compute descriptive statistics.
    Returns (overview, col_stats, correlation_pairs).
    Charts are generated on-demand via the make_* functions above.
    """
    if col_type_overrides:
        numeric_cols     = [c for c, t in col_type_overrides.items() if t == TYPE_NUMERIC]
        categorical_cols = [c for c, t in col_type_overrides.items() if t == TYPE_CATEGORICAL]
        datetime_cols    = [c for c, t in col_type_overrides.items() if t == TYPE_DATETIME]
        for col in numeric_cols:
            if not pd.api.types.is_numeric_dtype(df[col]):
                df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in datetime_cols:
            if not pd.api.types.is_datetime64_any_dtype(df[col]):
                df[col] = pd.to_datetime(df[col], errors="coerce")
    else:
        numeric_cols, categorical_cols, datetime_cols = _split_types(
            detect_column_types(df)
        )

    overview = DatasetOverview(
        filename=filename, rows=len(df), columns=len(df.columns),
        numeric_cols=numeric_cols, categorical_cols=categorical_cols,
        datetime_cols=datetime_cols,
        missing_cells=int(df.isnull().sum().sum()),
        duplicate_rows=int(df.duplicated().sum()),
    )

    col_stats: list[ColumnStats] = []

    for col in numeric_cols:
        s = df[col].dropna()
        if s.empty:
            continue
        col_stats.append(ColumnStats(
            name=col, dtype="numeric",
            count=int(s.count()),
            missing=int(df[col].isnull().sum()),
            missing_pct=_r(df[col].isnull().mean() * 100, 2),
            mean=_r(s.mean()), median=_r(s.median()), std=_r(s.std()),
            min=_r(s.min()),   max=_r(s.max()),
            q25=_r(s.quantile(0.25)), q75=_r(s.quantile(0.75)),
            skewness=_r(scipy_stats.skew(s)),
            kurtosis=_r(scipy_stats.kurtosis(s)),
            outlier_count=_iqr_outliers(s),
        ))

    for col in categorical_cols:
        s  = df[col]
        vc = s.value_counts()
        col_stats.append(ColumnStats(
            name=col, dtype="categorical",
            count=int(s.count()),
            missing=int(s.isnull().sum()),
            missing_pct=_r(s.isnull().mean() * 100, 2),
            unique_count=int(s.nunique()),
            top_value=str(vc.index[0]) if len(vc) > 0 else None,
            top_freq=int(vc.iloc[0])   if len(vc) > 0 else None,
        ))

    for col in datetime_cols:
        s = df[col]
        col_stats.append(ColumnStats(
            name=col, dtype="datetime",
            count=int(s.count()),
            missing=int(s.isnull().sum()),
            missing_pct=_r(s.isnull().mean() * 100, 2),
        ))

    correlation_pairs: list[dict] = []
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr()
        pairs = (
            corr.where(np.triu(np.ones_like(corr, dtype=bool), k=1))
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

    return overview, col_stats, correlation_pairs