"""
app.py – Streamlit entry point for the Data Analysis Report Generator.

Run:
    streamlit run app.py
"""

import io
import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()   # reads .env from the project root into os.environ

from models.schemas import AnalysisResult
from services.stats_service import analyze, make_scatter_with_trendline, make_time_series, make_grouped_bar, make_pairplot
from services.ai_service import generate_ai_summary
from services.pdf_service import generate_pdf


def _rf(value: float | None, decimals: int = 4) -> float | None:
    """Round a float that may be None — returns None if value is None."""
    return round(float(value), decimals) if value is not None else None

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataLens — AI Analysis",
    page_icon="📊",
    layout="wide",
)

# ── Minimal custom CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* Tighten top padding */
  .block-container { padding-top: 2rem; }

  /* Metric cards */
  [data-testid="metric-container"] {
    background: #f0f3fa;
    border: 1px solid #dce4f0;
    border-radius: 10px;
    padding: 12px 16px;
  }

  /* AI insight box */
  .ai-box {
    background: #fff8f5;
    border: 1px solid #fbd5c0;
    border-radius: 10px;
    padding: 18px 22px;
    font-size: 0.92rem;
    line-height: 1.75;
    white-space: pre-wrap;
  }

  /* Section divider label */
  .section-label {
    font-size: 0.75rem;
    font-weight: 600;
    color: #e85d26;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 4px;
  }
</style>
""", unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────────────
st.title("📊 DataLens")
st.caption("Upload a dataset → get statistical analysis, AI insights, and a downloadable PDF report.")
st.divider()


# ── Session state defaults ────────────────────────────────────────────────────
for key in ("result", "df", "pdf_bytes", "viz_charts", "col_types_confirmed", "confirmed_df"):
    if key not in st.session_state:
        st.session_state[key] = None
for key in ("col_overrides",):
    if key not in st.session_state:
        st.session_state[key] = None


# ── Step 1: File upload ───────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload your dataset",
    type=["csv", "xlsx", "xls"],
    help="CSV or Excel files up to 200 MB",
)

if uploaded_file:
    # Parse
    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
    except Exception as e:
        st.error(f"Could not parse file: {e}")
        st.stop()

    st.success(f"✅ **{uploaded_file.name}** loaded — {df.shape[0]:,} rows × {df.shape[1]} columns")

    # ── Step 2: Column type review ────────────────────────────────────────────
    st.divider()
    st.markdown('<p class="section-label">Step 2 — Review & confirm column types</p>',
                unsafe_allow_html=True)
    st.caption(
        "DataLens has auto-detected a type for each column. "
        "Use the dropdowns to correct any that look wrong, then click Confirm."
    )

    TYPE_OPTIONS = ["numeric", "categorical", "datetime", "ignore"]
    TYPE_ICONS   = {"numeric": "🔢", "categorical": "🔤", "datetime": "📅", "ignore": "🚫"}

    # Auto-detect types for the current file (used to pre-fill dropdowns)
    def _auto_detect(col: pd.Series) -> str:
        if pd.api.types.is_numeric_dtype(col):
            return "numeric"
        if pd.api.types.is_datetime64_any_dtype(col):
            return "datetime"
        try:
            pd.to_datetime(col)
            return "datetime"
        except Exception:
            return "categorical"

    # Build the review table — 4 columns per row for compactness
    overrides: dict[str, str] = {}
    cols_list = list(df.columns)
    N_COLS = 4
    for row_start in range(0, len(cols_list), N_COLS):
        row_cols = cols_list[row_start : row_start + N_COLS]
        grid = st.columns(N_COLS)
        for idx, col_name in enumerate(row_cols):
            auto = _auto_detect(df[col_name])
            sample_vals = df[col_name].dropna().head(3).tolist()
            sample_str  = ", ".join(str(v) for v in sample_vals)
            with grid[idx]:
                st.markdown(f"**{col_name}**")
                st.caption(f"Sample: {sample_str[:40]}")
                chosen = st.selectbox(
                    label=col_name,
                    options=TYPE_OPTIONS,
                    index=TYPE_OPTIONS.index(auto),
                    format_func=lambda t: f"{TYPE_ICONS[t]} {t}",
                    key=f"coltype_{col_name}",
                    label_visibility="collapsed",
                )
                overrides[col_name] = chosen

    st.session_state.col_overrides = overrides

    # Confirm button
    if st.button("✅ Confirm Column Types & Analyse", type="primary", width='stretch'):

        # Apply overrides — cast columns based on confirmed types
        df_confirmed = df.copy()
        for col_name, col_type in overrides.items():
            if col_type == "ignore":
                df_confirmed.drop(columns=[col_name], inplace=True)
            elif col_type == "numeric":
                df_confirmed[col_name] = pd.to_numeric(df_confirmed[col_name], errors="coerce")
            elif col_type == "datetime":
                df_confirmed[col_name] = pd.to_datetime(df_confirmed[col_name], errors="coerce")
            elif col_type == "categorical":
                df_confirmed[col_name] = df_confirmed[col_name].astype(str)

        st.session_state.col_types_confirmed = overrides
        st.session_state.confirmed_df        = df_confirmed

    # ── Step 3: Run analysis (only after confirmation) ────────────────────────
    if st.session_state.col_types_confirmed and st.session_state.confirmed_df is not None:
        df_confirmed = st.session_state.confirmed_df

        # Show confirmed types summary
        confirmed_types = st.session_state.col_types_confirmed
        numeric_confirmed  = [c for c, t in confirmed_types.items() if t == "numeric"]
        cat_confirmed      = [c for c, t in confirmed_types.items() if t == "categorical"]
        datetime_confirmed = [c for c, t in confirmed_types.items() if t == "datetime"]
        ignored_confirmed  = [c for c, t in confirmed_types.items() if t == "ignore"]

        with st.expander("✅ Confirmed column types", expanded=False):
            cc1, cc2, cc3, cc4 = st.columns(4)
            cc1.metric("🔢 Numeric",     len(numeric_confirmed))
            cc2.metric("🔤 Categorical", len(cat_confirmed))
            cc3.metric("📅 Datetime",    len(datetime_confirmed))
            cc4.metric("🚫 Ignored",     len(ignored_confirmed))
            if ignored_confirmed:
                st.caption(f"Ignored columns (excluded from analysis): {', '.join(ignored_confirmed)}")

        st.divider()

        with st.spinner("Running statistical analysis…"):
            overview, col_stats, correlation_pairs, viz_charts = analyze(
                df_confirmed, uploaded_file.name
            )

        api_key  = os.getenv("APIM_SUBSCRIPTION_KEY_LLM", "")
        base_url = os.getenv("URL_FLAMINGO_API", "")

        if not api_key or not base_url:
            ai_summary = "⚠️ AI summary unavailable — ensure URL_FLAMINGO_API and APIM_SUBSCRIPTION_KEY_LLM are set in your .env file."
        else:
            with st.spinner("Generating AI insights via LLM…"):
                try:
                    ai_summary = generate_ai_summary(
                        overview, col_stats, correlation_pairs,
                    )
                except Exception as e:
                    ai_summary = f"AI summary error: {e}"

        result = AnalysisResult(
            session_id="streamlit",
            overview=overview,
            column_stats=col_stats,
            correlation_pairs=correlation_pairs,
            ai_summary=ai_summary,
        )

        with st.spinner("Generating PDF report…"):
            pdf_bytes = generate_pdf(result, df_confirmed, viz_charts=viz_charts)

        st.session_state.result     = result
        st.session_state.df         = df_confirmed
        st.session_state.pdf_bytes  = pdf_bytes
        st.session_state.viz_charts = viz_charts


# ── Step 3: Display results ───────────────────────────────────────────────────
result: AnalysisResult = st.session_state.result

if result:
    ov = result.overview
    st.divider()

    # — Overview KPIs —
    st.markdown('<p class="section-label">Dataset Overview</p>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Rows",           f"{ov.rows:,}")
    c2.metric("Columns",        ov.columns)
    c3.metric("Numeric",        len(ov.numeric_cols))
    c4.metric("Categorical",    len(ov.categorical_cols))
    c5.metric("Missing Cells",  f"{ov.missing_cells:,}")
    c6.metric("Duplicate Rows", ov.duplicate_rows)

    st.divider()

    # — AI Insights —
    st.markdown('<p class="section-label">🤖 AI-Generated Insights</p>', unsafe_allow_html=True)
    st.markdown(f'<div class="ai-box">{result.ai_summary}</div>', unsafe_allow_html=True)

    st.divider()

    # — Numeric stats —
    numeric_stats = [c for c in result.column_stats if c.dtype == "numeric"]
    if numeric_stats:
        st.markdown('<p class="section-label">Numeric Column Statistics</p>', unsafe_allow_html=True)
        num_rows = [
            {
                "Column":   c.name,
                "Count":    c.count,
                "Mean":     _rf(c.mean),
                "Median":   _rf(c.median),
                "Std Dev":  _rf(c.std),
                "Min":      _rf(c.min),
                "Max":      _rf(c.max),
                "Skewness": _rf(c.skewness),
                "Outliers": c.outlier_count,
            }
            for c in numeric_stats
        ]
        st.dataframe(pd.DataFrame(num_rows), width='stretch', hide_index=True)

    # — Categorical stats —
    cat_stats = [c for c in result.column_stats if c.dtype == "categorical"]
    if cat_stats:
        st.markdown('<p class="section-label" style="margin-top:16px">Categorical Column Statistics</p>', unsafe_allow_html=True)
        cat_rows = [
            {
                "Column":         c.name,
                "Count":          c.count,
                "Missing %":      f"{c.missing_pct}%",
                "Unique Values":  c.unique_count,
                "Top Value":      c.top_value,
                "Top Frequency":  c.top_freq,
            }
            for c in cat_stats
        ]
        st.dataframe(pd.DataFrame(cat_rows), width='stretch', hide_index=True)

    # — Correlations —
    if result.correlation_pairs:
        st.divider()
        st.markdown('<p class="section-label">Top Correlations</p>', unsafe_allow_html=True)

        def strength(r):
            a = abs(r)
            if a >= 0.8: return "Very Strong"
            if a >= 0.6: return "Strong"
            if a >= 0.4: return "Moderate"
            if a >= 0.2: return "Weak"
            return "Negligible"

        corr_rows = [
            {
                "Column A":    p["col_a"],
                "Column B":    p["col_b"],
                "Pearson r":   p["correlation"],
                "Strength":    strength(p["correlation"]),
            }
            for p in result.correlation_pairs
        ]
        st.dataframe(pd.DataFrame(corr_rows), width='stretch', hide_index=True)


    # — Visualisations ─────────────────────────────────────────────────────────
    viz = st.session_state.viz_charts
    if viz:
        st.divider()

        # Distribution + KDE
        dist_kde = viz.get("distributions", {})
        if dist_kde:
            st.markdown('<p class="section-label">📈 Distribution Plots (Histogram + KDE)</p>',
                        unsafe_allow_html=True)
            st.caption("Dashed = mean · Dotted = median · Orange curve = KDE")
            cols = st.columns(2)
            for i, (col_name, buf) in enumerate(dist_kde.items()):
                buf.seek(0)
                cols[i % 2].image(buf, width=340, caption=col_name)

        # Box plots
        box_plots = viz.get("box_plots", {})
        if box_plots:
            st.divider()
            st.markdown('<p class="section-label">📦 Box Plots — Outlier Visualisation</p>',
                        unsafe_allow_html=True)
            st.caption("Box = IQR (Q1–Q3) · Whiskers = 1.5× IQR · Orange dots = outliers")
            cols = st.columns(2)
            for i, (col_name, buf) in enumerate(box_plots.items()):
                buf.seek(0)
                cols[i % 2].image(buf, width=340, caption=col_name)

        # Correlation heatmap
        heatmap_buf = viz.get("corr_heatmap")
        if heatmap_buf:
            st.divider()
            st.markdown('<p class="section-label">🔥 Correlation Heatmap</p>',
                        unsafe_allow_html=True)
            st.caption("Red = positive · Blue = negative · Lower triangle only")
            heatmap_buf.seek(0)
            st.image(heatmap_buf, width=560)

        # Categorical bar charts
        cat_bar = viz.get("cat_bar", {})
        if cat_bar:
            st.divider()
            st.markdown('<p class="section-label">📊 Categorical Columns — Top Value Counts</p>',
                        unsafe_allow_html=True)
            cols = st.columns(2)
            for i, (col_name, buf) in enumerate(cat_bar.items()):
                buf.seek(0)
                cols[i % 2].image(buf, width=340, caption=col_name)

        # Categorical pie charts
        cat_pie = viz.get("cat_pie", {})
        if cat_pie:
            st.divider()
            st.markdown('<p class="section-label">🥧 Categorical Columns — Value Distribution</p>',
                        unsafe_allow_html=True)
            cols = st.columns(2)
            for i, (col_name, buf) in enumerate(cat_pie.items()):
                buf.seek(0)
                cols[i % 2].image(buf, width=340, caption=col_name)


    # — Multi-Variable Analysis ────────────────────────────────────────────────
    st.divider()
    st.markdown('<p class="section-label">🔬 Multi-Variable Analysis</p>',
                unsafe_allow_html=True)
    st.caption("Explore relationships between variables interactively.")

    _numeric  = [c.name for c in result.column_stats if c.dtype == "numeric"]
    _catcols  = [c.name for c in result.column_stats if c.dtype == "categorical"]
    _datecols = [c.name for c in result.column_stats if c.dtype == "datetime"]
    _df       = st.session_state.df

    # ── Tab layout ────────────────────────────────────────────────────────────
    mv_tabs = st.tabs([
        "📍 Scatter + Trend",
        "🔢 Scatter Matrix",
        "📅 Time Series",
        "📊 Grouped Bar",
    ])

    # ── Tab 1: Scatter + Trend Line ───────────────────────────────────────────
    with mv_tabs[0]:
        if len(_numeric) < 2:
            st.info("Need at least 2 numeric columns for scatter plots.")
        else:
            sc1, sc2, sc3 = st.columns(3)
            x_col   = sc1.selectbox("X axis",          options=_numeric, key="sc_x")
            y_col   = sc2.selectbox("Y axis",          options=_numeric,
                                     index=min(1, len(_numeric)-1), key="sc_y")
            grp_options = ["None"] + _catcols
            grp_col = sc3.selectbox("Colour by (optional)", options=grp_options,
                                     key="sc_grp")
            color_col = None if grp_col == "None" else grp_col

            if x_col != y_col:
                buf = make_scatter_with_trendline(_df, x_col, y_col, color_col)
                buf.seek(0)
                st.image(buf, width=600)
            else:
                st.warning("Please select different columns for X and Y.")

    # ── Tab 2: Scatter Matrix (Pairplot) ──────────────────────────────────────
    with mv_tabs[1]:
        if len(_numeric) < 2:
            st.info("Need at least 2 numeric columns for a scatter matrix.")
        else:
            default_sel = _numeric[:min(5, len(_numeric))]
            selected_num = st.multiselect(
                "Select numeric columns (2–6 recommended)",
                options=_numeric,
                default=default_sel,
                key="pairplot_cols",
            )
            if len(selected_num) < 2:
                st.warning("Select at least 2 columns.")
            else:
                with st.spinner("Rendering scatter matrix…"):
                    buf = make_pairplot(_df, selected_num, max_cols=6)
                if buf:
                    buf.seek(0)
                    n = len(selected_num)
                    st.image(buf, width=min(700, n * 130))
                else:
                    st.info("Not enough data to render scatter matrix.")

    # ── Tab 3: Time Series ────────────────────────────────────────────────────
    with mv_tabs[2]:
        if not _datecols:
            st.info("No datetime column detected in the dataset.")
        elif not _numeric:
            st.info("No numeric columns available to plot over time.")
        else:
            ts1, ts2 = st.columns(2)
            date_col = ts1.selectbox("Date / time column",
                                      options=_datecols, key="ts_date")
            val_cols = ts2.multiselect("Values to plot (up to 4)",
                                        options=_numeric,
                                        default=_numeric[:min(2, len(_numeric))],
                                        key="ts_vals")
            if not val_cols:
                st.warning("Select at least one numeric column to plot.")
            else:
                with st.spinner("Rendering time series…"):
                    buf = make_time_series(_df, date_col, val_cols, max_series=4)
                if buf:
                    buf.seek(0)
                    st.image(buf, width=680)
                else:
                    st.info("Could not render time series — check the date column has valid dates.")

    # ── Tab 4: Grouped Bar ────────────────────────────────────────────────────
    with mv_tabs[3]:
        if not _catcols:
            st.info("No categorical columns detected in the dataset.")
        elif not _numeric:
            st.info("No numeric columns available.")
        else:
            gb1, gb2, gb3 = st.columns(3)
            gb_num  = gb1.selectbox("Numeric column",   options=_numeric,  key="gb_num")
            gb_grp  = gb2.selectbox("Group by",         options=_catcols,  key="gb_grp")
            gb_agg  = gb3.selectbox("Aggregation",
                                     options=["mean", "median", "sum", "count"],
                                     key="gb_agg")
            with st.spinner("Rendering grouped bar…"):
                buf = make_grouped_bar(_df, gb_num, gb_grp, agg=gb_agg)
            if buf:
                buf.seek(0)
                st.image(buf, width=520)
            else:
                st.info("Not enough data to render grouped bar chart.")

    # — PDF download —
    st.divider()
    filename = ov.filename.rsplit(".", 1)[0] + "_report.pdf"
    st.download_button(
        label="⬇️ Download PDF Report",
        data=st.session_state.pdf_bytes,
        file_name=filename,
        mime="application/pdf",
        type="primary",
        width='stretch',
    )