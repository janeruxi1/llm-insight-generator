"""
stats_service.py  Statistical analysis using pandas + scipy.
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
def _detect_col_types(df: pd.DataFrame) -> tuple[list, list, list]:
    numeric_cols, categorical_cols, datetime_cols = [], [], []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            datetime_cols.append(col)
        else:
            try:
                pd.to_datetime(df[col])
                datetime_cols.append(col)
            except Exception:
                categorical_cols.append(col)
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

def analyze(df: pd.DataFrame, filename: str,
            col_type_override: tuple[list, list, list] | None = None) -> tuple[
            DatasetOverview,
            list[ColumnStats],
            list[dict],
            dict,   # viz_charts: named chart buffers for web app + PDF
        ]:
    if col_type_override is not None:
        numeric_cols, categorical_cols, datetime_cols = col_type_override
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
    }

    return overview, col_stats, correlation_pairs, viz_charts