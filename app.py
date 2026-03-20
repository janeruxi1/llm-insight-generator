"""
app.py  Streamlit entry point for the Data Analysis Report Generator.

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
from services.stats_service import analyze
from services.ai_service import generate_ai_summary
from services.pdf_service import generate_pdf


# ── Helper functions ───────────────────────────────────────────────────────────────
def _rf(value: float | None, decimals: int = 4) -> float | None:
    """Round a float that may be None — returns None if value is None."""
    return round(float(value), decimals) if value is not None else None

def _review_column_types(df: pd.DataFrame,
                          detected: tuple[list, list, list]) -> dict[str, str]:
    """
    Render a column-type review table with dropdowns.
    Returns {col_name: chosen_type} for all columns.
    """
    numeric_cols, categorical_cols, datetime_cols = detected
    type_map: dict[str, str] = {}
    for col in numeric_cols:
        type_map[col] = "numeric"
    for col in categorical_cols:
        type_map[col] = "categorical"
    for col in datetime_cols:
        type_map[col] = "datetime"

    TYPE_OPTIONS = ["numeric", "categorical", "datetime"]

    st.markdown('<p class="section-label">🔍 Review Column Types</p>',
                unsafe_allow_html=True)
    st.caption("Check that each column has been assigned the correct type. "
               "Change any that look wrong, then click Analyse.")

    # Header row
    h1, h2, h3, h4, h5 = st.columns([3, 2, 2, 2, 1])
    h1.markdown("**Column**")
    h2.markdown("**Sample Values**")
    h3.markdown("**Detected Type**")
    h4.markdown("**Override (if wrong)**")
    h5.markdown("**Include**")

    overrides: dict[str, str] = {}
    for col in df.columns:
        detected_type = type_map.get(col, "categorical")
        sample = ", ".join(str(v) for v in df[col].dropna().head(3).tolist())
        if len(sample) > 40:
            sample = sample[:40] + "…"

        c1, c2, c3, c4 ,c5= st.columns([3, 2, 2, 2, 1])
        c1.markdown(f"`{col}`")
        c2.markdown(f"<small>{sample}</small>", unsafe_allow_html=True)
        c3.markdown(f"`{detected_type}`")
        chosen = c4.selectbox(
            label="",
            options=TYPE_OPTIONS,
            index=TYPE_OPTIONS.index(detected_type),
            key=f"coltype_{col}",
            label_visibility="collapsed",
        )
        included = c5.checkbox(
            label="",
            value=True,
            key=f"include_{col}",
            label_visibility="collapsed",
        )
        overrides[col] = {"type":chosen,"include":included}

    return overrides


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Data Analysis Generator with AI",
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
st.title("📊 Data Analysis Generator with AI")
st.caption("Upload a dataset → Get statistical analysis &  AI insights → Download PDF report.")
st.divider()


# ── Session state defaults ────────────────────────────────────────────────────
for key in ("result", "df", "pdf_bytes", "viz_charts","overrides"):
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
    
    # ── Step 2: Review column types ───────────────────────────────────────────
    from services.stats_service import _detect_col_types
    detected = _detect_col_types(df)
    overrides = _review_column_types(df, detected)

    # ── Step 3: Run analysis ──────────────────────────────────────────────────
    if st.button("🔍 Analyse Dataset", type="primary", width='stretch'):
        with st.spinner("Running statistical analysis…"):
            # Apply any column type overrides the user made
            numeric_cols     = [c for c, v in overrides.items() if v["include"] and v["type"] == "numeric"]
            categorical_cols = [c for c, v in overrides.items() if v["include"] and v["type"] == "categorical"]
            datetime_cols    = [c for c, v in overrides.items() if v["include"] and v["type"] == "datetime"]

            # Slice df to only included columns so no excluded column
            # can leak into any chart or stat computation
            included_cols = numeric_cols + categorical_cols + datetime_cols
            df_filtered = df[included_cols].copy()

            overview, col_stats, correlation_pairs, viz_charts = analyze(
                df_filtered, uploaded_file.name,
                col_type_override=(numeric_cols, categorical_cols, datetime_cols),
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
            pdf_bytes = generate_pdf(result, df_filtered, viz_charts=viz_charts)

        # Persist to session state so results survive reruns
        st.session_state.result     = result
        st.session_state.df         = df_filtered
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