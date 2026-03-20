"""
app.py – DataLens: AI-powered portfolio analysis.

Flow:
  1. Choose data source: CSV upload OR Oracle DB query
  2. Review & confirm column types
  3. Compute stats → AI summary
  4. Dataset summary table → AI summary → Interactive charts → AI chat
  5. Save charts to PDF → Download
"""
import io
import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from models.schemas import AnalysisResult
from services.stats_service import analyze, make_line_chart, make_scatter_plot, make_box_plot, make_bar_chart
from services.ai_service import generate_ai_summary, chat_with_data
from services.pdf_service import generate_pdf
from services.db_service import run_query, test_connection


import re

def _rf(value: float | None, decimals: int = 4) -> float | None:
    return round(float(value), decimals) if value is not None else None


def _md_to_html(text: str) -> str:
    """
    Convert LLM markdown to safe HTML for web display.
    Handles **bold**, corrupted asterisk variants (∗), paragraph breaks.
    """
    # Normalise unicode asterisk variants (∗∗ → **) that some LLMs emit
    text = text.replace("∗∗", "**").replace("∗", "*")
    # Remove any double-nested bold like (**+$1.2M**) (**+6.3%**)
    # by collapsing adjacent bold spans into one
    text = re.sub(r'\*\*([^*]+)\*\*\s*\*\*([^*]+)\*\*',
                  lambda m: f"<b>{m.group(1)} {m.group(2)}</b>", text)
    # Convert remaining **bold** to <b>bold</b>
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    # Paragraph breaks
    text = text.replace('\n\n', '<br><br>')
    text = text.replace('\n', '<br>')
    return text


def _rebuild_pdf(result, df) -> None:
    """Rebuild PDF from current chart gallery and session state options."""
    gallery     = st.session_state.chart_gallery or {}
    pdf_entries = [v for v in gallery.values() if v.get("in_pdf")]
    charts_list = [{"bytes": v["bytes"], "title": v["title"],
                    "caption": v["caption"]} for v in pdf_entries]
    # Build selected chat history — only exchanges ticked by user
    full_history   = st.session_state.chat_history or []
    selections     = st.session_state.chat_selections or {}
    selected_chat  = _get_selected_chat(full_history, selections)
    st.session_state.pdf_bytes = generate_pdf(
        result, df,
        charts=charts_list if charts_list else None,
        chat_history=selected_chat if selected_chat else None,
    )


def _get_selected_chat(history: list, selections: dict) -> list:
    """
    Return only the selected user/assistant exchange pairs.
    selections: {exchange_index: bool} — index is 0-based exchange number.
    If selections is empty (no checkboxes set yet), return empty list.
    """
    pairs = []
    msgs  = [m for m in history if m.get("role") in ("user", "assistant")]
    for i in range(0, len(msgs) - 1, 2):
        user_msg = msgs[i]
        asst_msg = msgs[i + 1] if i + 1 < len(msgs) else None
        if user_msg.get("role") == "user" and asst_msg:
            pairs.append((i // 2, user_msg, asst_msg))
    # Return only selected exchanges — default False (opt-in)
    selected = []
    for idx, user_msg, asst_msg in pairs:
        if selections.get(idx, False):
            selected.append(user_msg)
            selected.append(asst_msg)
    return selected


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataLens — AI Portfolio Analysis",
    page_icon="📊",
    layout="wide",
)

st.markdown("""
<style>
  /* ── Brand palette ─────────────────────────────────────────
     Purple100:      #2D0C6D  (primary headers, nav)
     LightPurple100: #625AAB  (secondary, borders)
     Navy100:        #04315B  (body text, dark backgrounds)
     Green100:       #427D26  (success, positive values)
     LightGreen100:  #74A433  (hover, mild positive)
     Berry100:       #9F237A  (accent highlights, CTAs)
  ─────────────────────────────────────────────────────────── */

  .block-container { padding-top: 2rem; }

  /* Metric cards */
  [data-testid="metric-container"] {
    background: #f3f0f9;
    border: 1px solid #625AAB;
    border-left: 4px solid #2D0C6D;
    border-radius: 8px;
    padding: 12px 16px;
  }
  [data-testid="metric-container"] [data-testid="stMetricLabel"] {
    color: #625AAB;
    font-weight: 600;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  [data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #2D0C6D;
    font-weight: 700;
  }

  /* AI insight box */
  .ai-box {
    background: #faf8ff;
    border: 1px solid #625AAB;
    border-left: 4px solid #9F237A;
    border-radius: 8px;
    padding: 18px 22px;
    font-size: 0.91rem;
    line-height: 1.8;
    white-space: pre-wrap;
    color: #04315B;
  }

  /* Section label */
  .section-label {
    font-size: 0.72rem;
    font-weight: 700;
    color: #9F237A;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 4px;
  }

  /* Dividers */
  hr { border-color: #e8e0f5 !important; }

  /* Primary buttons */
  .stButton > button[kind="primary"] {
    background-color: #2D0C6D !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    border-radius: 6px !important;
  }
  .stButton > button[kind="primary"]:hover {
    background-color: #625AAB !important;
  }

  /* Download button */
  .stDownloadButton > button {
    background-color: #427D26 !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    border-radius: 6px !important;
  }
  .stDownloadButton > button:hover {
    background-color: #74A433 !important;
  }

  /* Tabs */
  .stTabs [data-baseweb="tab"] {
    color: #625AAB;
    font-weight: 600;
  }
  .stTabs [aria-selected="true"] {
    color: #2D0C6D !important;
    border-bottom-color: #9F237A !important;
  }

  /* Info / warning / success boxes */
  .stAlert[data-baseweb="notification"] {
    border-radius: 6px;
  }

  /* Sidebar (if used) */
  section[data-testid="stSidebar"] {
    background-color: #2D0C6D;
  }
</style>
""", unsafe_allow_html=True)

st.title("📊 DataLens")
st.caption("Upload CSV or query Oracle  →  AI analysis  →  PDF report")
st.divider()

# ── Session state ─────────────────────────────────────────────────────────────
for key in (
    "result", "df", "pdf_bytes",
    "col_types_confirmed", "confirmed_df", "col_overrides",
    "raw_df", "query_source", "chat_history",
    "db_verified", "data_source", "chart_bufs", "chart_gallery", "analysis_done", "chat_selections",
):
    if key not in st.session_state:
        st.session_state[key] = None

# Ensure chart_bufs is always a dict (never None after first analysis)
if st.session_state.chart_bufs is None:
    st.session_state.chart_bufs = {}


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Choose data source
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="section-label">Step 1 — Choose Data Source</p>',
            unsafe_allow_html=True)

data_source = st.radio(
    "How would you like to load your data?",
    options=["📁 Upload CSV / Excel file", "🗄 Connect to Oracle Database"],
    horizontal=True,
    key="data_source_radio",
)
st.session_state.data_source = data_source
st.divider()

# ── Option A: File upload ─────────────────────────────────────────────────────
if data_source == "📁 Upload CSV / Excel file":
    st.markdown('<p class="section-label">Step 2 — Upload Your File</p>',
                unsafe_allow_html=True)
    st.caption("CSV or Excel (.xlsx / .xls) supported.")

    uploaded_file = st.file_uploader(
        "Upload dataset", type=["csv", "xlsx", "xls"],
        key="file_uploader", label_visibility="collapsed",
    )
    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith(".csv") \
                 else pd.read_excel(uploaded_file)
            # Only reset downstream if this is a new file
            if st.session_state.query_source != uploaded_file.name:
                for k in ("col_types_confirmed", "confirmed_df", "result",
                          "df", "pdf_bytes", "chat_history", "chart_bufs"):
                    st.session_state[k] = None
                st.session_state.chart_bufs = {}
            st.session_state.raw_df       = df
            st.session_state.query_source = uploaded_file.name
            st.success(f"✅ **{uploaded_file.name}** — "
                       f"**{df.shape[0]:,} rows × {df.shape[1]} columns**")
        except Exception as e:
            st.error(f"Could not parse file: {e}")

# ── Option B: Oracle DB ───────────────────────────────────────────────────────
else:
    st.markdown('<p class="section-label">Step 2 — Connect & Query Oracle</p>',
                unsafe_allow_html=True)

    if st.session_state.db_verified:
        st.success("✅ Database connection verified.")
        if st.button("🔄 Re-test Connection", key="btn_retest"):
            st.session_state.db_verified = None
            st.rerun()
    else:
        st.caption("Credentials are read from `.env` "
                   "(DB_HOST, DB_PORT, DB_SERVICE, DB_USER, DB_PASSWORD).")
        if st.button("🔗 Test Database Connection", type="primary", key="btn_test"):
            with st.spinner("Connecting to Oracle…"):
                ok, msg = test_connection()
            if ok:
                st.success(msg)
                st.session_state.db_verified = True
            else:
                st.error(msg)
                st.session_state.db_verified = False

    if st.session_state.db_verified:
        st.caption("Aggregate in Oracle where possible — keep results "
                   "under 300,000 rows for best performance.")
        sql_query = st.text_area(
            "SQL Query",
            value="SELECT * FROM your_schema.your_table WHERE ROWNUM <= 50000",
            height=120, key="sql_query", label_visibility="collapsed",
        )
        run_col, _ = st.columns([1, 4])
        if run_col.button("▶ Run Query & Load Data",
                          type="primary", key="btn_run"):
            if not sql_query.strip():
                st.warning("Please enter a SQL query.")
            else:
                with st.spinner("Running query…"):
                    try:
                        df = run_query(sql_query)
                        for k in ("col_types_confirmed", "confirmed_df", "result",
                                  "df", "pdf_bytes", "chat_history",
                                  "chart_bufs", "chart_gallery", "analysis_done",
                                  "chat_selections"):
                            st.session_state[k] = None
                        st.session_state.chart_bufs   = {}
                        st.session_state.chart_gallery = {}
                        st.session_state.chat_selections = {}
                        st.session_state.raw_df       = df
                        st.session_state.query_source = sql_query.strip()[:80]
                        st.rerun()
                    except Exception as e:
                        st.error(f"Query failed: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Column type review
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.raw_df is not None:
    df = st.session_state.raw_df
    st.divider()
    st.markdown('<p class="section-label">Step 3 — Review & Confirm Column Types</p>',
                unsafe_allow_html=True)
    st.caption("Auto-detected types shown below. Correct any that look wrong, "
               "then click Confirm & Analyse.")

    TYPE_OPTIONS = ["Numeric", "Categorical", "Datetime", "Skip"]
    TYPE_ICONS   = {"Numeric": "🔢", "Categorical": "🔤",
                    "Datetime": "📅", "Skip": "🚫"}

    def _auto_detect(col: pd.Series) -> str:  # type: ignore[type-arg]
        if pd.api.types.is_numeric_dtype(col):        return "Numeric"
        if pd.api.types.is_datetime64_any_dtype(col): return "Datetime"
        # If values look like YYYY-MM (year-month category) keep as Categorical
        sample = col.dropna().head(10).astype(str)
        if sample.str.match(r'^\d{4}-\d{2}$').all():
            return "Categorical"
        # Only attempt datetime parse if column name suggests it's a date
        date_keywords = ("date", "period", "time", "dt", "day", "month", "year")
        col_lower = col.name.lower() if hasattr(col, "name") else ""
        name_suggests_date = any(k in col_lower for k in date_keywords)
        if name_suggests_date:
            try:
                pd.to_datetime(col)
                return "Datetime"
            except Exception:
                pass
        return "Categorical"

    overrides: dict[str, str] = {}
    for row_start in range(0, len(df.columns), 4):
        row_cols = list(df.columns)[row_start: row_start + 4]
        grid = st.columns(4)
        for idx, col_name in enumerate(row_cols):
            auto       = _auto_detect(df[col_name])
            sample_str = ", ".join(str(v) for v in df[col_name].dropna().head(3))
            with grid[idx]:
                st.markdown(f"**{col_name}**")
                st.caption(f"Sample: {sample_str[:40]}")
                chosen = st.selectbox(
                    label=col_name, options=TYPE_OPTIONS,
                    index=TYPE_OPTIONS.index(auto),
                    format_func=lambda t: f"{TYPE_ICONS[t]} {t}",
                    key=f"coltype_{col_name}",
                    label_visibility="collapsed",
                )
                overrides[col_name] = chosen

    st.session_state.col_overrides = overrides

    if st.button("✅ Confirm Column Types & Analyse",
                 type="primary", key="btn_confirm", width="stretch"):
        df_confirmed = df.copy()
        for col_name, col_type in overrides.items():
            if col_type == "Skip":
                df_confirmed.drop(columns=[col_name], inplace=True)
            elif col_type == "Numeric":
                df_confirmed[col_name] = pd.to_numeric(
                    df_confirmed[col_name], errors="coerce")
            elif col_type == "Datetime":
                df_confirmed[col_name] = pd.to_datetime(
                    df_confirmed[col_name], errors="coerce")
            else:
                df_confirmed[col_name] = df_confirmed[col_name].astype(str)
        st.session_state.col_types_confirmed = overrides
        st.session_state.confirmed_df        = df_confirmed


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Compute stats + AI summary (runs ONCE, guarded by analysis_done flag)
# ══════════════════════════════════════════════════════════════════════════════
if (st.session_state.col_types_confirmed
        and st.session_state.confirmed_df is not None
        and not st.session_state.analysis_done):
    df_confirmed    = st.session_state.confirmed_df
    confirmed_types = st.session_state.col_types_confirmed

    with st.expander("✅ Confirmed column types", expanded=False):
        cc1, cc2, cc3, cc4 = st.columns(4)
        cc1.metric("🔢 Numeric",
                   len([c for c, t in confirmed_types.items() if t == "Numeric"]))
        cc2.metric("🔤 Categorical",
                   len([c for c, t in confirmed_types.items() if t == "Categorical"]))
        cc3.metric("📅 Datetime",
                   len([c for c, t in confirmed_types.items() if t == "Datetime"]))
        cc4.metric("🚫 Skipped",
                   len([c for c, t in confirmed_types.items() if t == "Skip"]))
        skipped = [c for c, t in confirmed_types.items() if t == "Skip"]
        if skipped:
            st.caption(f"Skipped: {', '.join(skipped)}")

    st.divider()

    with st.spinner("Computing statistics…"):
        overview, col_stats, correlation_pairs = analyze(
            df_confirmed,
            st.session_state.query_source or "database_query",
            col_type_overrides=confirmed_types,
        )

    api_key  = os.getenv("APIM_SUBSCRIPTION_KEY_LLM", "")
    base_url = os.getenv("URL_FLAMINGO_API", "")
    ai_ok    = bool(api_key and base_url)

    if ai_ok:
        with st.spinner("Generating AI summary…"):
            try:
                ai_summary = generate_ai_summary(
                    overview, col_stats, correlation_pairs,
                    df=df_confirmed)
            except Exception as e:
                ai_summary = f"AI summary error: {e}"
    else:
        ai_summary = ("⚠️ AI unavailable — set URL_FLAMINGO_API and "
                      "APIM_SUBSCRIPTION_KEY_LLM in .env")

    result = AnalysisResult(
        session_id="streamlit",
        overview=overview,
        column_stats=col_stats,
        correlation_pairs=correlation_pairs,
        ai_summary=ai_summary,
    )

    # Generate initial PDF (no charts yet)
    with st.spinner("Generating PDF…"):
        pdf_bytes = generate_pdf(result, df_confirmed)

    st.session_state.result       = result
    st.session_state.df           = df_confirmed
    st.session_state.pdf_bytes    = pdf_bytes
    st.session_state.chat_history = []
    st.session_state.chart_bufs   = {}
    st.session_state.chart_gallery   = {}
    st.session_state.chat_selections = {}
    st.session_state.analysis_done   = True


# ══════════════════════════════════════════════════════════════════════════════
# RESULTS — matches web app order exactly:
#   1. Dataset Summary table
#   2. AI Summary
#   3. Interactive Charts (with save-to-PDF checkboxes)
#   4. AI Chat
#   5. PDF download
# ══════════════════════════════════════════════════════════════════════════════
result: AnalysisResult = st.session_state.result

if result:
    ov     = result.overview
    _df_r  = st.session_state.df
    _num   = [c.name for c in result.column_stats if c.dtype == "numeric"]
    _cat   = [c.name for c in result.column_stats if c.dtype == "categorical"]
    _date  = [c.name for c in result.column_stats if c.dtype == "datetime"]
    _all   = list(_df_r.columns) if _df_r is not None else []

    st.divider()

    # ── 1. Data Quality Dashboard ─────────────────────────────────────────────
    st.markdown('<p class="section-label">🔍 Data Quality</p>',
                unsafe_allow_html=True)

    _total_cells = ov.rows * ov.columns

    # ── KPI row ───────────────────────────────────────────────────────────────
    kq1, kq2, kq3, kq4, kq5 = st.columns(5)
    kq1.metric("Rows",          f"{ov.rows:,}")
    kq2.metric("Columns",       f"{ov.columns}")
    kq3.metric("Duplicate Rows",
               f"{ov.duplicate_rows:,}",
               delta=f"{ov.duplicate_rows / ov.rows * 100:.1f}% of rows"
               if ov.rows else None,
               delta_color="inverse")
    kq4.metric("Missing Cells",
               f"{ov.missing_cells:,}",
               delta=f"{ov.missing_cells / _total_cells * 100:.2f}% of all cells"
               if _total_cells else None,
               delta_color="inverse")
    kq5.metric("Complete Rows",
               f"{ov.rows - ov.duplicate_rows:,}",
               delta=f"{(ov.rows - ov.duplicate_rows) / ov.rows * 100:.1f}%"
               if ov.rows else None)

    # ── Per-column quality table ───────────────────────────────────────────────
    quality_rows = []
    for c in result.column_stats:
        missing_pct = c.missing_pct or 0.0

        # Quality flag
        if missing_pct >= 20:
            flag = "🔴 High missing"
        elif missing_pct >= 5:
            flag = "🟡 Some missing"
        elif missing_pct > 0:
            flag = "🟢 Low missing"
        else:
            flag = "✅ Complete"

        row: dict = {
            "Column":      c.name,
            "Type":        c.dtype.capitalize(),
            "Non-null":    f"{c.count:,}",
            "Missing":     f"{int(c.missing):,}",
            "Missing %":   f"{missing_pct:.1f}%",
            "Quality":     flag,
        }

        if c.dtype == "numeric":
            row["Unique / Range"] = f"{c.min:,.2f} → {c.max:,.2f}"
        elif c.dtype == "categorical":
            row["Unique / Range"] = f"{c.unique_count:,} unique"
        else:
            row["Unique / Range"] = "—"

        quality_rows.append(row)

    if quality_rows:
        quality_df = pd.DataFrame(quality_rows)
        # Highlight rows with missing data
        def _highlight_quality(row):
            pct = float(row["Missing %"].replace("%", ""))
            if pct >= 20:
                return ["background-color: #fff0f0"] * len(row)
            elif pct >= 5:
                return ["background-color: #fffbea"] * len(row)
            return [""] * len(row)

        st.dataframe(
            quality_df.style.apply(_highlight_quality, axis=1),
            width="stretch", hide_index=True,
        )

    # ── Data quality warnings ─────────────────────────────────────────────────
    warnings_list = []
    if ov.duplicate_rows > 0:
        dup_pct = ov.duplicate_rows / ov.rows * 100
        warnings_list.append(
            f"⚠️ **{ov.duplicate_rows:,} duplicate rows** ({dup_pct:.1f}%) detected. "
            "Consider deduplication before analysis."
        )
    high_missing = [c for c in result.column_stats if (c.missing_pct or 0) >= 20]
    some_missing = [c for c in result.column_stats if 5 <= (c.missing_pct or 0) < 20]
    if high_missing:
        cols_str = ", ".join(f"**{c.name}**" for c in high_missing[:5])
        warnings_list.append(
            f"🔴 {len(high_missing)} column(s) with ≥20% missing values: {cols_str}"
        )
    if some_missing:
        cols_str = ", ".join(f"**{c.name}**" for c in some_missing[:5])
        warnings_list.append(
            f"🟡 {len(some_missing)} column(s) with 5–20% missing values: {cols_str}"
        )
    if not warnings_list:
        st.success("✅ No data quality issues detected — dataset looks clean.")
    else:
        for w in warnings_list:
            st.warning(w)

    st.divider()

    # ── 2. AI Summary ─────────────────────────────────────────────────────────
    st.markdown('<p class="section-label">🤖 AI-Generated Summary</p>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="ai-box">{_md_to_html(result.ai_summary)}</div>',
                unsafe_allow_html=True)
    st.divider()

    # ── 3. Interactive Charts ─────────────────────────────────────────────────
    st.markdown('<p class="section-label">📊 Interactive Charts</p>',
                unsafe_allow_html=True)
    st.caption("Plot as many charts as you like. Each new chart is added to the "
               "gallery below — tick which ones to include in the PDF.")

    # Initialise gallery in session state
    if "chart_gallery" not in st.session_state or st.session_state.chart_gallery is None:
        st.session_state.chart_gallery = {}   # {unique_key: {bytes, title, caption, in_pdf}}

    chart_tabs = st.tabs(["📈 Line Chart", "🔵 Scatter Plot", "📦 Box Plot", "📊 Bar Chart"])

    # ── Line Chart fragment ────────────────────────────────────────────────────
    @st.fragment
    def _line_chart_fragment(num_cols, all_cols, cat_cols, df, result):
        st.caption("Trends over time or categories. "
                   "Optionally split into multiple lines by a group column.")
        if not all_cols:
            st.info("No data loaded.")
            return

        lc1, lc2, lc3, lc4, lc5 = st.columns(5)
        lc_x       = lc1.selectbox("X axis", all_cols, key="lc_x")
        lc_y       = lc2.multiselect("Y axis (numeric)", num_cols,
                                      default=num_cols[:1], key="lc_y")
        lc_grp     = lc3.selectbox("Group by", ["None"] + cat_cols, key="lc_grp")
        lc_agg     = lc4.selectbox("Aggregation",
                                    ["sum","mean","median","count"], key="lc_agg")
        lc_grp_val = None if lc_grp == "None" else lc_grp

        if lc5.button("▶ Plot & Save", key="btn_line", type="primary"):
            if not lc_y:
                st.warning("Select at least one Y column.")
            else:
                with st.spinner("Rendering chart…"):
                    buf = make_line_chart(df, lc_x, lc_y,
                                          group_col=lc_grp_val, agg=lc_agg)
                if buf:
                    buf.seek(0)
                    img_bytes = buf.read()
                    chart_key = (f"line|{lc_x}|{'_'.join(lc_y[:2])}"
                                 f"|{lc_grp_val or ''}|{lc_agg}")
                    title = (f"Line Chart — {', '.join(lc_y[:2])} over {lc_x}"
                             + (f" (grouped by {lc_grp_val})" if lc_grp_val else ""))
                    caption = (f"Aggregation: {lc_agg}"
                               + (f"  ·  Grouped by: {lc_grp_val}" if lc_grp_val else ""))
                    if st.session_state.chart_gallery is None:
                        st.session_state.chart_gallery = {}
                    st.session_state.chart_gallery[chart_key] = {
                        "bytes":   img_bytes,
                        "title":   title,
                        "caption": caption,
                        "type":    "line",
                        "in_pdf":  st.session_state.chart_gallery.get(
                                       chart_key, {}).get("in_pdf", True),
                    }
                    # Show chart immediately
                    with st.spinner("Updating PDF…"):
                        _rebuild_pdf(result, df)
                    st.rerun()
                else:
                    st.warning("Could not render chart — check column selections.")

    # ── Scatter Plot fragment ──────────────────────────────────────────────────
    @st.fragment
    def _scatter_chart_fragment(num_cols, cat_cols, df, result):
        st.caption("Relationship between two numeric columns. "
                   "OLS trend line shows r (correlation) and p (significance).")
        if len(num_cols) < 2:
            st.info("Need at least 2 numeric columns.")
            return

        sc1, sc2, sc3, sc4 = st.columns(4)
        sc_x       = sc1.selectbox("X axis", num_cols, key="sc_x")
        sc_y       = sc2.selectbox("Y axis", num_cols,
                                    index=min(1, len(num_cols)-1), key="sc_y")
        sc_col     = sc3.selectbox("Colour by", ["None"] + cat_cols, key="sc_col")
        sc_col_val = None if sc_col == "None" else sc_col

        if sc4.button("▶ Plot & Save", key="btn_scatter", type="primary"):
            if sc_x == sc_y:
                st.warning("Select different columns for X and Y.")
            else:
                with st.spinner("Rendering chart…"):
                    buf = make_scatter_plot(df, sc_x, sc_y, color_col=sc_col_val)
                if buf:
                    buf.seek(0)
                    img_bytes = buf.read()
                    chart_key = f"scatter|{sc_x}|{sc_y}|{sc_col_val or ''}"
                    title = f"Scatter Plot — {sc_y} vs {sc_x}"
                    caption = ("OLS trend line  ·  r = Pearson correlation  ·  p = significance"
                               + (f"  ·  Coloured by: {sc_col_val}" if sc_col_val else ""))
                    if st.session_state.chart_gallery is None:
                        st.session_state.chart_gallery = {}
                    st.session_state.chart_gallery[chart_key] = {
                        "bytes":   img_bytes,
                        "title":   title,
                        "caption": caption,
                        "type":    "scatter",
                        "in_pdf":  st.session_state.chart_gallery.get(
                                       chart_key, {}).get("in_pdf", True),
                    }
                    with st.spinner("Updating PDF…"):
                        _rebuild_pdf(result, df)
                    st.rerun()
                else:
                    st.warning("Could not render chart.")

    # ── Box Plot fragment ──────────────────────────────────────────────────────
    @st.fragment
    def _box_chart_fragment(num_cols, cat_cols, df, result):
        st.caption("Distribution, IQR, and outliers. "
                   "Group by a categorical column to compare segments.")
        if not num_cols:
            st.info("Need at least 1 numeric column.")
            return

        bp1, bp2, bp3 = st.columns(3)
        bp_val     = bp1.selectbox("Numeric column", num_cols, key="bp_val")
        bp_grp     = bp2.selectbox("Group by", ["None"] + cat_cols, key="bp_grp")
        bp_grp_val = None if bp_grp == "None" else bp_grp

        if bp3.button("▶ Plot & Save", key="btn_box", type="primary"):
            with st.spinner("Rendering chart…"):
                buf = make_box_plot(df, bp_val, group_col=bp_grp_val)
            if buf:
                buf.seek(0)
                img_bytes = buf.read()
                chart_key = f"box|{bp_val}|{bp_grp_val or ''}"
                title = (f"Box Plot — {bp_val}"
                         + (f" by {bp_grp_val}" if bp_grp_val else ""))
                caption = ("Box = IQR  ·  Whiskers = 1.5× IQR  ·  Dots = outliers"
                           + ("  ·  Top 12 groups by median" if bp_grp_val else ""))
                if st.session_state.chart_gallery is None:
                    st.session_state.chart_gallery = {}
                st.session_state.chart_gallery[chart_key] = {
                    "bytes":   img_bytes,
                    "title":   title,
                    "caption": caption,
                    "type":    "box",
                    "in_pdf":  st.session_state.chart_gallery.get(
                                   chart_key, {}).get("in_pdf", True),
                }
                with st.spinner("Updating PDF…"):
                    _rebuild_pdf(result, df)
                st.rerun()
            else:
                st.warning("Could not render chart.")

    with chart_tabs[0]:
        _line_chart_fragment(_num, _all, _cat, _df_r, result)
    with chart_tabs[1]:
        _scatter_chart_fragment(_num, _cat, _df_r, result)
    with chart_tabs[2]:
        _box_chart_fragment(_num, _cat, _df_r, result)

    # ── Bar Chart fragment ─────────────────────────────────────────────────────
    @st.fragment
    def _bar_chart_fragment(num_cols, cat_cols, date_cols, df, result):
        st.caption("Aggregate a numeric column by a categorical column. "
                   "Use Top N to limit large categorical columns to the most "
                   "significant values. Optionally group bars by a second category.")
        if not cat_cols or not num_cols:
            st.info("Need at least 1 numeric and 1 categorical column.")
            return

        bc1, bc2, bc3, bc4 = st.columns(4)
        bc_cat   = bc1.selectbox("Category (X axis)", cat_cols, key="bc_cat")
        bc_num   = bc2.selectbox("Numeric (Y axis)", num_cols, key="bc_num")
        bc_agg   = bc3.selectbox("Aggregation",
                                  ["sum","mean","median","count"], key="bc_agg")
        # Include date cols in Group by so period columns like YEAR_MONTH_CAT appear
        _group_options = [c for c in cat_cols + date_cols if c != bc_cat]
        bc_color = bc4.selectbox("Group by (optional)",
                                  ["None"] + _group_options,
                                  key="bc_color")
        bc_color_val = None if bc_color == "None" else bc_color

        # Top N slider — show unique count as context
        n_unique = df[bc_cat].nunique() if bc_cat in df.columns else 0
        bc5, bc6 = st.columns([2, 3])
        use_topn = bc5.checkbox(
            f"Limit to Top N  ({n_unique:,} unique values)",
            value=n_unique > 20,
            key="bc_use_topn",
        )
        top_n = 0
        if use_topn:
            top_n = bc6.slider(
                "Top N categories",
                min_value=5, max_value=min(100, n_unique),
                value=min(20, n_unique),
                key="bc_topn",
            )

        orient = st.radio("Orientation", ["Horizontal", "Vertical"],
                           horizontal=True, key="bc_orient")

        if st.button("▶ Plot & Save", key="btn_bar", type="primary"):
            with st.spinner("Rendering chart…"):
                buf = make_bar_chart(
                    df, bc_cat, bc_num,
                    agg=bc_agg,
                    top_n=top_n,
                    orientation=orient.lower(),
                    color_col=bc_color_val,
                )
            if buf:
                buf.seek(0)
                img_bytes = buf.read()
                chart_key = (f"bar|{bc_cat}|{bc_num}|{bc_agg}"
                             f"|{top_n}|{bc_color_val or ''}|{orient}")
                suffix = f" (Top {top_n})" if top_n else ""
                title  = (f"Bar Chart — {bc_agg.capitalize()} of {bc_num} "
                          f"by {bc_cat}{suffix}"
                          + (f" grouped by {bc_color_val}" if bc_color_val else ""))
                caption = (f"Aggregation: {bc_agg}  ·  {orient}"
                           + (f"  ·  Top {top_n} of {n_unique:,} values"
                              if top_n else f"  ·  All {n_unique:,} values")
                           + (f"  ·  Grouped by: {bc_color_val}"
                              if bc_color_val else ""))
                if st.session_state.chart_gallery is None:
                    st.session_state.chart_gallery = {}
                st.session_state.chart_gallery[chart_key] = {
                    "bytes":   img_bytes,
                    "title":   title,
                    "caption": caption,
                    "type":    "bar",
                    "in_pdf":  st.session_state.chart_gallery.get(
                                   chart_key, {}).get("in_pdf", True),
                }
                with st.spinner("Updating PDF…"):
                    _rebuild_pdf(result, df)
                st.rerun()
            else:
                st.warning("Could not render chart — check column selections.")

    with chart_tabs[3]:
        _bar_chart_fragment(_num, _cat, _date, _df_r, result)

    # ── Chart Gallery — show all saved charts with PDF toggles ────────────────
    gallery = st.session_state.chart_gallery or {}
    if gallery:
        st.divider()
        st.markdown('<p class="section-label">🖼 Chart Gallery</p>',
                    unsafe_allow_html=True)
        pdf_count = len([v for v in gallery.values() if v.get("in_pdf")])
        st.caption(f"{len(gallery)} chart(s) saved  ·  "
                   f"{pdf_count} selected for PDF. "
                   "Untick any chart to exclude it from the report.")

        # Show charts in rows of 2
        keys = list(gallery.keys())
        for row_start in range(0, len(keys), 2):
            row_keys = keys[row_start: row_start + 2]
            cols = st.columns(2)
            for col, key in zip(cols, row_keys):
                entry = gallery[key]
                with col:
                    st.image(entry["bytes"], use_container_width=True)
                    st.caption(f"**{entry['title']}**  \n{entry['caption']}")
                    checked = st.checkbox(
                        "📄 Include in PDF",
                        key=f"gallery_cb_{key}",
                        value=entry.get("in_pdf", True),
                    )
                    if checked != st.session_state.chart_gallery[key].get("in_pdf", True):
                        st.session_state.chart_gallery[key]["in_pdf"] = checked
                        _rebuild_pdf(result, st.session_state.df)
                    else:
                        st.session_state.chart_gallery[key]["in_pdf"] = checked
                    if st.button("🗑 Remove", key=f"gallery_rm_{key}"):
                        del st.session_state.chart_gallery[key]
                        _rebuild_pdf(result, st.session_state.df)
                        st.rerun()



    # ── 4. AI Chat ────────────────────────────────────────────────────────────
    st.divider()
    st.markdown('<p class="section-label">💬 Chat with Your Data</p>',
                unsafe_allow_html=True)
    st.caption("Ask follow-up questions about your dataset, portfolio trends, "
               "policy types, states, counties, or any specific values.")

    # Build full domain-aware context so the LLM can answer specific questions
    # about actual values — not just column-level statistics
    from services.ai_service import _build_domain_payload
    _chat_context = _build_domain_payload(_df_r) if _df_r is not None else {
        "dataset": {"rows": ov.rows, "columns": ov.columns, "filename": ov.filename},
        "ai_summary": result.ai_summary[:400],
    }

    if st.session_state.chat_history is None:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        st.chat_message(msg["role"]).write(msg["content"])

    user_q = st.chat_input("Ask a question about your data…")
    if user_q:
        st.chat_message("user").write(user_q)
        api_key = os.getenv("APIM_SUBSCRIPTION_KEY_LLM", "")
        if not api_key:
            st.chat_message("assistant").write(
                "⚠️ AI chat unavailable — APIM_SUBSCRIPTION_KEY_LLM not set.")
        else:
            with st.spinner("Thinking…"):
                try:
                    answer = chat_with_data(
                        user_q,
                        st.session_state.chat_history,
                        _chat_context,
                        df=_df_r,
                    )
                except Exception as e:
                    answer = f"Error: {e}"
            st.chat_message("assistant").write(answer)
            st.session_state.chat_history += [
                {"role": "user",      "content": user_q},
                {"role": "assistant", "content": answer},
            ]

        if st.button("🗑 Clear chat", key="clear_chat"):
            st.session_state.chat_history = []
            st.rerun()

    # ── 5. PDF download ───────────────────────────────────────────────────────
    st.divider()
    st.markdown('<p class="section-label">📄 Download PDF Report</p>',
                unsafe_allow_html=True)

    gallery     = st.session_state.chart_gallery or {}
    pdf_entries = {k: v for k, v in gallery.items() if v.get("in_pdf")}
    chat_msgs   = st.session_state.chat_history or []

    # PDF options
    opt1, opt2 = st.columns(2)
    with opt1:
        if pdf_entries:
            st.caption(f"📊 **{len(pdf_entries)}** chart(s) included. "
                       "Manage in the Chart Gallery above.")
        else:
            st.caption("No charts selected. The PDF will contain the "
                       "AI summary and dataset table only.")
    with opt2:
        if chat_msgs:
            n_exchanges = len([m for m in chat_msgs if m.get("role") == "user"])
            st.caption(f"💬 **Chat history** — {n_exchanges} exchange(s). "
                       "Select which to include in the PDF:")
        else:
            st.caption("No chat history yet.")

    # Per-exchange chat selection (full width, below the two columns)
    if chat_msgs:
        if st.session_state.chat_selections is None:
            st.session_state.chat_selections = {}

        user_msgs = [(i, m) for i, m in enumerate(chat_msgs)
                     if m.get("role") == "user"]
        asst_msgs = {i: m for i, m in enumerate(chat_msgs)
                     if m.get("role") == "assistant"}

        # Pair user messages with their assistant responses
        exchange_idx = 0
        paired = []
        for msg_i, user_msg in user_msgs:
            asst_msg = asst_msgs.get(msg_i + 1)
            if asst_msg:
                paired.append((exchange_idx, user_msg, asst_msg))
                exchange_idx += 1

        if paired:
            # Select all / deselect all buttons
            sel_col1, sel_col2, _ = st.columns([1, 1, 4])
            if sel_col1.button("✅ Select all", key="chat_sel_all"):
                for idx, _, _ in paired:
                    st.session_state.chat_selections[idx] = True
                    # Also set the widget key so checkbox renders as checked
                    st.session_state[f"chat_sel_{idx}"] = True
                _rebuild_pdf(result, st.session_state.df)
                st.rerun()
            if sel_col2.button("☐ Deselect all", key="chat_desel_all"):
                for idx, _, _ in paired:
                    st.session_state.chat_selections[idx] = False
                    # Also set the widget key so checkbox renders as unchecked
                    st.session_state[f"chat_sel_{idx}"] = False
                _rebuild_pdf(result, st.session_state.df)
                st.rerun()

            for idx, user_msg, asst_msg in paired:
                # Strip context header from user message for display
                q_text = user_msg.get("content", "")
                if "=== PORTFOLIO DATA CONTEXT" in q_text:
                    q_text = q_text.split("=== END CONTEXT ===")[-1].strip()
                    if q_text.startswith("Question:"):
                        q_text = q_text[len("Question:"):].strip()
                a_text = asst_msg.get("content", "")

                with st.expander(
                    f"Exchange {idx + 1}: {q_text[:80]}{'…' if len(q_text) > 80 else ''}",
                    expanded=False,
                ):
                    st.markdown(f"**Q:** {q_text}")
                    st.markdown(f"**A:** {a_text[:300]}{'…' if len(a_text) > 300 else ''}")
                    # Initialise widget state from chat_selections if not already set
                    if f"chat_sel_{idx}" not in st.session_state:
                        st.session_state[f"chat_sel_{idx}"] = \
                            st.session_state.chat_selections.get(idx, False)
                    checked = st.checkbox(
                        "📄 Include in PDF",
                        key=f"chat_sel_{idx}",
                    )
                    if checked != st.session_state.chat_selections.get(idx, False):
                        st.session_state.chat_selections[idx] = checked
                        _rebuild_pdf(result, st.session_state.df)

        n_selected = sum(1 for v in st.session_state.chat_selections.values() if v)
        if n_selected:
            st.caption(f"📄 {n_selected} of {len(paired)} exchange(s) will be included in PDF.")

    qs = st.session_state.query_source or "report"
    if st.session_state.pdf_bytes:
        st.download_button(
            label="⬇️ Download PDF Report",
            data=st.session_state.pdf_bytes,
            file_name=qs.replace(" ", "_")[:40] + "_report.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )