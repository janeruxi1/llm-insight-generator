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
from services.stats_service import (
    analyze, make_scatter_with_trendline, make_time_series,
    make_faceted_bar, make_grouped_bar_side_by_side, make_pairplot,
    make_anomaly_detection, make_trend_decomposition,
    make_cluster_analysis, make_feature_importance,
)
from services.ai_service import (
    generate_ai_summary, generate_key_findings,
    generate_chart_explanation, generate_column_suggestions,
    chat_with_data,
)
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
for key in ("result", "df", "pdf_bytes", "viz_charts", "col_types_confirmed",
            "confirmed_df", "key_findings", "col_suggestions", "chat_history",
            "col_overrides"):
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

    TYPE_OPTIONS = ["Numeric", "Categorical", "Datetime", "Skip"]
    TYPE_ICONS   = {"Numeric": "🔢", "Categorical": "🔤", "Datetime": "📅", "Skip": "🚫"}

    # Auto-detect types for the current file (used to pre-fill dropdowns)
    def _auto_detect(col: pd.Series) -> str:
        if pd.api.types.is_numeric_dtype(col):
            return "Numeric"
        if pd.api.types.is_datetime64_any_dtype(col):
            return "Datetime"
        try:
            pd.to_datetime(col)
            return "Datetime"
        except Exception:
            return "Categorical"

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
        numeric_confirmed  = [c for c, t in confirmed_types.items() if t == "Numeric"]
        cat_confirmed      = [c for c, t in confirmed_types.items() if t == "Categorical"]
        datetime_confirmed = [c for c, t in confirmed_types.items() if t == "Datetime"]
        ignored_confirmed  = [c for c, t in confirmed_types.items() if t == "Skip"]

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
                df_confirmed, uploaded_file.name,
                col_type_overrides=st.session_state.col_types_confirmed,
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

        # Key findings
        key_findings = ""
        col_suggestions = ""
        if api_key and base_url:
            with st.spinner("Identifying key findings…"):
                try:
                    key_findings = generate_key_findings(
                        overview, col_stats, correlation_pairs,
                    )
                except Exception as e:
                    key_findings = f"Could not generate findings: {e}"
            with st.spinner("Analysing which columns to investigate…"):
                try:
                    col_suggestions = generate_column_suggestions(
                        col_stats, correlation_pairs, key_findings,
                    )
                except Exception as e:
                    col_suggestions = f"Could not generate suggestions: {e}"

        result = AnalysisResult(
            session_id="streamlit",
            overview=overview,
            column_stats=col_stats,
            correlation_pairs=correlation_pairs,
            ai_summary=ai_summary,
        )

        with st.spinner("Generating PDF report…"):
            pdf_bytes = generate_pdf(result, df_confirmed, viz_charts=viz_charts)

        st.session_state.result          = result
        st.session_state.df              = df_confirmed
        st.session_state.pdf_bytes       = pdf_bytes
        st.session_state.viz_charts      = viz_charts
        st.session_state.key_findings    = key_findings
        st.session_state.col_suggestions = col_suggestions
        st.session_state.chat_history    = []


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

    # — Key Findings ───────────────────────────────────────────────────────────
    if st.session_state.key_findings:
        st.markdown('<p class="section-label">🎯 Top 3 Key Findings</p>',
                    unsafe_allow_html=True)
        st.markdown(f'<div class="ai-box">{st.session_state.key_findings}</div>',
                    unsafe_allow_html=True)
        st.divider()

    # — Column Investigation Suggestions ──────────────────────────────────────
    if st.session_state.col_suggestions:
        with st.expander("💡 AI Recommended Columns to Investigate Further"):
            st.markdown(st.session_state.col_suggestions)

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
        "📊 Grouped Bar (Side by Side)",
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
            gb1, gb2, gb3, gb4 = st.columns(4)
            gb_num   = gb1.selectbox("Numeric column",
                                      options=_numeric, key="gb_num")
            gb_grp   = gb2.selectbox("X axis (group by)",
                                      options=_catcols, key="gb_grp")
            gb_agg   = gb3.selectbox("Aggregation",
                                      options=["mean", "median", "sum", "count"],
                                      key="gb_agg")
            facet_options = ["None"] + [c for c in _catcols if c != gb_grp]
            gb_facet = gb4.selectbox("Facet by (optional)",
                                      options=facet_options, key="gb_facet")
            facet_col = None if gb_facet == "None" else gb_facet

            with st.spinner("Rendering grouped bar…"):
                buf = make_faceted_bar(_df, gb_num, gb_grp,
                                       facet_col=facet_col, agg=gb_agg)
            if buf:
                buf.seek(0)
                st.image(buf, width=680)
            else:
                st.info("Not enough data to render grouped bar chart.")


    # ── Tab 5: Grouped Bar Side by Side ───────────────────────────────────────
    with mv_tabs[4]:
        st.caption("Multiple bars side by side per X category — useful for "
                   "comparing a metric across locations or segments over time.")
        if not _catcols or not _numeric:
            st.info("Need at least 1 numeric and 2 categorical columns.")
        else:
            sb1, sb2, sb3, sb4 = st.columns(4)
            sb_num  = sb1.selectbox("Numeric (Y axis)",
                                     options=_numeric, key="sb_num")
            sb_x    = sb2.selectbox("X axis",
                                     options=_catcols, key="sb_x")
            sb_grp  = sb3.selectbox("Group by (bar colour)",
                                     options=[c for c in _catcols if c != sb_x],
                                     key="sb_grp")
            sb_agg  = sb4.selectbox("Aggregation",
                                     options=["sum", "mean", "median", "count"],
                                     key="sb_agg")
            sb_topn = st.slider("Top N X values to show",
                                 min_value=5, max_value=30,
                                 value=20, key="sb_topn")

            with st.spinner("Rendering chart…"):
                buf = make_grouped_bar_side_by_side(
                    _df, sb_num, sb_x, sb_grp,
                    top_n_x=sb_topn, agg=sb_agg,
                )
            if buf:
                buf.seek(0)
                st.image(buf, width=900)
            else:
                st.info("Not enough data to render — check your column selections.")

    # — Advanced Analysis ──────────────────────────────────────────────────────
    st.divider()
    st.markdown('<p class="section-label">🧪 Advanced Analysis</p>',
                unsafe_allow_html=True)

    _df_adv   = st.session_state.df
    _numeric  = [c.name for c in result.column_stats if c.dtype == "numeric"]
    _catcols  = [c.name for c in result.column_stats if c.dtype == "categorical"]
    _datecols = [c.name for c in result.column_stats if c.dtype == "datetime"]

    adv_tabs = st.tabs([
        "🚨 Anomaly Detection",
        "📉 Trend Decomposition",
        "🔵 Cluster Analysis",
        "🎯 Feature Importance",
    ])

    # ── Tab 1: Anomaly Detection ──────────────────────────────────────────────
    with adv_tabs[0]:
        st.caption("Isolation Forest detects rows that behave unusually "
                   "across all numeric columns — useful for finding "
                   "mis-priced risks or data entry errors.")
        if len(_numeric) < 1:
            st.info("Need at least 1 numeric column.")
        else:
            cont = st.slider("Sensitivity (expected anomaly %)",
                             min_value=1, max_value=20, value=5,
                             key="anom_cont") / 100
            if st.button("Run Anomaly Detection", key="btn_anomaly"):
                with st.spinner("Running Isolation Forest…"):
                    anom_df, anom_buf = make_anomaly_detection(
                        _df_adv, _numeric, contamination=cont
                    )
                if anom_buf:
                    anom_buf.seek(0)
                    st.image(anom_buf, width=680)
                    n_anom = int(anom_df["is_anomaly"].sum()) if not anom_df.empty else 0
                    st.caption(f"**{n_anom}** anomalous rows flagged "
                               f"({cont*100:.0f}% contamination threshold)")

                    # Show anomalous rows
                    if not anom_df.empty and n_anom > 0:
                        with st.expander(f"View {n_anom} flagged rows"):
                            flagged = anom_df[anom_df["is_anomaly"]].sort_values(
                                "anomaly_score"
                            )
                            st.dataframe(flagged, width='stretch',
                                         hide_index=True)

                    # AI explanation
                    api_key = os.getenv("APIM_SUBSCRIPTION_KEY_LLM", "")
                    if api_key and not anom_df.empty:
                        with st.spinner("Getting AI explanation…"):
                            try:
                                ctx = {
                                    "chart_type": "anomaly detection scatter + score distribution",
                                    "n_anomalies": n_anom,
                                    "total_rows": len(anom_df),
                                    "contamination": cont,
                                    "columns_analysed": _numeric,
                                    "anomaly_score_stats": {
                                        "mean": round(float(anom_df["anomaly_score"].mean()), 4),
                                        "min":  round(float(anom_df["anomaly_score"].min()), 4),
                                    },
                                }
                                expl = generate_chart_explanation("anomaly detection", ctx)
                                st.info(f"💬 **AI Insight:** {expl}")
                            except Exception:
                                pass
                else:
                    st.warning("Not enough data to run anomaly detection "
                               "(need 20+ rows with numeric columns).")

    # ── Tab 2: Trend Decomposition ────────────────────────────────────────────
    with adv_tabs[1]:
        st.caption("STL decomposition separates a time series into "
                   "trend, seasonal pattern, and residual noise — "
                   "revealing underlying portfolio growth or loss trends.")
        if not _datecols:
            st.info("No datetime column detected. Assign a column as "
                    "'datetime' in the Review Column Types step.")
        elif not _numeric:
            st.info("Need at least 1 numeric column.")
        else:
            td1, td2, td3 = st.columns(3)
            td_date = td1.selectbox("Date column",   _datecols, key="td_date")
            td_val  = td2.selectbox("Value column",  _numeric,  key="td_val")
            td_per  = td3.number_input("Seasonal period (0 = auto)",
                                        min_value=0, max_value=365,
                                        value=0, key="td_period")
            period = None if td_per == 0 else int(td_per)

            if st.button("Run Decomposition", key="btn_decomp"):
                with st.spinner("Decomposing time series…"):
                    res_stl, stl_buf = make_trend_decomposition(
                        _df_adv, td_date, td_val, period=period
                    )
                if stl_buf:
                    stl_buf.seek(0)
                    st.image(stl_buf, width=680)

                    api_key = os.getenv("APIM_SUBSCRIPTION_KEY_LLM", "")
                    if api_key and res_stl is not None:
                        with st.spinner("Getting AI explanation…"):
                            try:
                                ctx = {
                                    "chart_type": "STL time series decomposition",
                                    "value_column": td_val,
                                    "date_column":  td_date,
                                    "trend_direction": "increasing" if float(
                                        res_stl.trend.dropna().iloc[-1]
                                    ) > float(res_stl.trend.dropna().iloc[0])
                                    else "decreasing",
                                    "seasonal_strength": round(float(
                                        res_stl.seasonal.std() /
                                        (res_stl.seasonal.std() + res_stl.resid.std() + 1e-9)
                                    ), 3),
                                }
                                expl = generate_chart_explanation(
                                    "STL trend decomposition", ctx
                                )
                                st.info(f"💬 **AI Insight:** {expl}")
                            except Exception:
                                pass
                else:
                    st.warning("Could not decompose — need 14+ observations "
                               "with a valid date column.")

    # ── Tab 3: Cluster Analysis ───────────────────────────────────────────────
    with adv_tabs[2]:
        st.caption("K-Means groups similar policies/risks together. "
                   "Each cluster represents a distinct segment of the portfolio "
                   "— useful for identifying concentration or pricing tiers.")
        if len(_numeric) < 2:
            st.info("Need at least 2 numeric columns for clustering.")
        else:
            cl1, cl2 = st.columns(2)
            cl_cols = cl1.multiselect(
                "Columns to cluster on",
                options=_numeric,
                default=_numeric[:min(4, len(_numeric))],
                key="cl_cols",
            )
            cl_k = cl2.number_input(
                "Number of clusters (0 = auto)",
                min_value=0, max_value=10, value=0, key="cl_k"
            )
            k = None if cl_k == 0 else int(cl_k)

            if st.button("Run Cluster Analysis", key="btn_cluster"):
                if len(cl_cols) < 2:
                    st.warning("Select at least 2 columns.")
                else:
                    with st.spinner("Running K-Means clustering…"):
                        cl_df, cl_profile, cl_buf = make_cluster_analysis(
                            _df_adv, cl_cols, n_clusters=k
                        )
                    if cl_buf:
                        cl_buf.seek(0)
                        st.image(cl_buf, width=680)

                        if not cl_profile.empty:
                            st.markdown("**Cluster Profiles (mean values)**")
                            st.dataframe(cl_profile, width='stretch')

                        api_key = os.getenv("APIM_SUBSCRIPTION_KEY_LLM", "")
                        if api_key and not cl_profile.empty:
                            with st.spinner("Getting AI explanation…"):
                                try:
                                    ctx = {
                                        "chart_type": "K-Means cluster analysis",
                                        "n_clusters": len(cl_profile),
                                        "columns_used": cl_cols,
                                        "cluster_profiles": cl_profile.to_dict(),
                                    }
                                    expl = generate_chart_explanation(
                                        "cluster analysis", ctx
                                    )
                                    st.info(f"💬 **AI Insight:** {expl}")
                                except Exception:
                                    pass
                    else:
                        st.warning("Not enough data to cluster "
                                   "(need 10+ rows, 2+ numeric columns).")

    # ── Tab 4: Feature Importance ─────────────────────────────────────────────
    with adv_tabs[3]:
        st.caption("Random Forest identifies which columns most strongly "
                   "predict your target variable — e.g. which risk factors "
                   "drive claim frequency or loss ratio.")
        all_cols = _numeric + _catcols
        if len(all_cols) < 2:
            st.info("Need at least 2 columns for feature importance.")
        else:
            fi1, fi2 = st.columns(2)
            fi_target = fi1.selectbox("Target column to predict",
                                       options=all_cols, key="fi_target")
            fi_feats  = fi2.multiselect(
                "Feature columns",
                options=[c for c in all_cols if c != fi_target],
                default=[c for c in _numeric if c != fi_target][:6],
                key="fi_feats",
            )

            if st.button("Run Feature Importance", key="btn_fi"):
                if not fi_feats:
                    st.warning("Select at least 1 feature column.")
                else:
                    with st.spinner("Training Random Forest…"):
                        fi_df, fi_buf = make_feature_importance(
                            _df_adv, fi_target, fi_feats
                        )
                    if fi_buf:
                        fi_buf.seek(0)
                        st.image(fi_buf, width=560)
                        if not fi_df.empty:
                            with st.expander("Full importance table"):
                                st.dataframe(fi_df, width='stretch',
                                             hide_index=True)

                        api_key = os.getenv("APIM_SUBSCRIPTION_KEY_LLM", "")
                        if api_key and not fi_df.empty:
                            with st.spinner("Getting AI explanation…"):
                                try:
                                    ctx = {
                                        "chart_type": "Random Forest feature importance",
                                        "target": fi_target,
                                        "top_features": fi_df.head(5).to_dict("records"),
                                    }
                                    expl = generate_chart_explanation(
                                        "feature importance", ctx
                                    )
                                    st.info(f"💬 **AI Insight:** {expl}")
                                except Exception:
                                    pass
                    else:
                        st.warning("Could not compute feature importance "
                                   "(need 20+ rows).")


    # — AI Chat Interface ──────────────────────────────────────────────────────
    st.divider()
    st.markdown('<p class="section-label">💬 Chat with Your Data</p>',
                unsafe_allow_html=True)
    st.caption("Ask follow-up questions about the dataset, findings, or analysis.")

    # Build data context once (compact summary for token efficiency)
    _numeric_stats = [c for c in result.column_stats if c.dtype == "numeric"]
    _chat_context = {
        "dataset":      result.overview.model_dump(),
        "top_correlations": result.correlation_pairs[:5],
        "numeric_summary": [
            {"col": c.name, "mean": c.mean, "std": c.std,
             "min": c.min, "max": c.max, "outliers": c.outlier_count}
            for c in _numeric_stats[:10]
        ],
        "key_findings": st.session_state.key_findings or "",
    }

    # Display chat history
    # Ensure chat_history is always a list
    if st.session_state.chat_history is None:
        st.session_state.chat_history = []
    # Display chat history
    if st.session_state.chat_history:
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.chat_message("user").write(msg["content"])
            else:
                st.chat_message("assistant").write(msg["content"])

    # Chat input
    user_q = st.chat_input("Ask a question about your data…")
    if user_q:
        st.chat_message("user").write(user_q)
        api_key = os.getenv("APIM_SUBSCRIPTION_KEY_LLM", "")
        if not api_key:
            st.chat_message("assistant").write(
                "⚠️ AI chat unavailable — APIM_SUBSCRIPTION_KEY_LLM not set."
            )
        else:
            with st.spinner("Thinking…"):
                try:
                    answer = chat_with_data(
                        user_q,
                        st.session_state.chat_history,
                        _chat_context,
                    )
                except Exception as e:
                    answer = f"Error: {e}"

            st.chat_message("assistant").write(answer)
            st.session_state.chat_history.append(
                {"role": "user",      "content": user_q}
            )
            st.session_state.chat_history.append(
                {"role": "assistant", "content": answer}
            )

        if st.button("🗑 Clear chat", key="clear_chat"):
            st.session_state.chat_history = []
            st.rerun()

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