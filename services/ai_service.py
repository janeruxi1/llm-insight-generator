"""
ai_service.py – LLM integration via Munich Re's APIM gateway (Llama 3.3-70B).

Key design:
  - generate_ai_summary receives the actual DataFrame and pre-aggregates it
    so the LLM gets real totals per period/policy_type/state — not generic stats.
  - chat_with_data also uses the pre-aggregated context for accurate answers.

Required .env variables:
    URL_FLAMINGO_API          – full APIM endpoint URL
    APIM_SUBSCRIPTION_KEY_LLM – APIM subscription key
    CORPORATE_CERT_PATH       – path to Munich Re root CA cert (no quotes)
"""
import os
import certifi
import warnings
import json
import time
import tempfile
import requests
import pandas as pd
from dotenv import load_dotenv
from pathlib import Path
from models.schemas import DatasetOverview, ColumnStats

warnings.filterwarnings("ignore")
load_dotenv(dotenv_path=Path(".") / ".env")

# ── Environment variables ─────────────────────────────────────────────────────
URL_FLAMINGO_API           = os.getenv("URL_FLAMINGO_API")
APIM_SUBSCRIPTION_KEY_LLM = os.getenv("APIM_SUBSCRIPTION_KEY_LLM")
CORPORATE_CERT_PATH        = os.getenv("CORPORATE_CERT_PATH")


# ── Combined SSL cert bundle ──────────────────────────────────────────────────
def _build_combined_cert_bundle() -> str:
    with open(certifi.where(), "r", encoding="utf-8") as f:
        bundle = f.read()
    if CORPORATE_CERT_PATH and os.path.exists(CORPORATE_CERT_PATH):
        try:
            with open(CORPORATE_CERT_PATH, "r", encoding="utf-8") as f:
                bundle += "\n" + f.read()
        except Exception:
            pass
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".pem", delete=False, encoding="utf-8"
    )
    tmp.write(bundle)
    tmp.flush()
    tmp.close()
    return tmp.name


_COMBINED_CERT_BUNDLE = _build_combined_cert_bundle()


# ── LLM response extractor ────────────────────────────────────────────────────
def _extract_text(resp_json: dict) -> str:
    if isinstance(resp_json, dict):
        if "choices" in resp_json and resp_json["choices"]:
            ch0 = resp_json["choices"][0]
            if isinstance(ch0, dict):
                msg = ch0.get("message")
                if isinstance(msg, dict) and "content" in msg:
                    return msg["content"]
                if "text" in ch0:
                    return ch0["text"]
        for k in ["result", "output", "output_text", "answer", "content", "message"]:
            v = resp_json.get(k)
            if isinstance(v, str) and v.strip():
                return v
            if isinstance(v, dict) and "content" in v:
                return v["content"]
    return json.dumps(resp_json, indent=2)[:4000]


# ── Core LLM caller ───────────────────────────────────────────────────────────
def _call_llm(
    user_prompt: str,
    system_prompt: str,
    max_tokens: int = 800,
    timeout_s: int = 120,
    max_retries: int = 2,
) -> str:
    if not URL_FLAMINGO_API:
        raise ValueError("URL_FLAMINGO_API is not set in .env")
    if not APIM_SUBSCRIPTION_KEY_LLM:
        raise ValueError("APIM_SUBSCRIPTION_KEY_LLM is not set in .env")

    headers = {
        "Content-Type":              "application/json",
        "Cache-Control":             "no-cache",
        "Ocp-Apim-Subscription-Key": APIM_SUBSCRIPTION_KEY_LLM,
    }
    payload = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        "temperature": 0.2,
        "max_tokens":  max_tokens,
    }

    last_err = None
    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(
                URL_FLAMINGO_API,
                headers=headers,
                json=payload,
                timeout=timeout_s,
                verify=_COMBINED_CERT_BUNDLE,
            )
            if resp.status_code >= 400:
                raise requests.HTTPError(
                    f"HTTP {resp.status_code}. Body={resp.text[:500]}",
                    response=resp,
                )
            ct = resp.headers.get("Content-Type", "")
            return _extract_text(resp.json()) \
                   if "application/json" in ct.lower() else resp.text
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(2.0 * (attempt + 1))
            else:
                raise RuntimeError(
                    f"LLM call failed after {max_retries} retries. "
                    f"Last error: {last_err}"
                ) from last_err


# ══════════════════════════════════════════════════════════════════════════════
# DOMAIN-AWARE PAYLOAD BUILDER
# Detects period / policy type / state columns and builds real aggregations
# so the LLM receives actual totals, not calculated approximations.
# ══════════════════════════════════════════════════════════════════════════════

def _find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return the first matching column name (case-insensitive)."""
    lower_map = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    return None


def _fmt_num(v: float) -> str:
    """Format large numbers with commas and no unnecessary decimals."""
    if abs(v) >= 1_000_000:
        return f"{v:,.0f}"
    if abs(v) >= 1_000:
        return f"{v:,.0f}"
    return f"{v:,.2f}"


def _pct(new: float, old: float) -> float | None:
    """Safe percentage change. Returns None if old is zero."""
    if old == 0:
        return None
    return round((new - old) / abs(old) * 100, 2)


def _mom_changes(current: dict, prior: dict,
                 risk_col_key: str, tiv_col_key: str) -> dict:
    """
    Compute month-over-month absolute and percentage changes
    for risk_count and TIV between two period dicts.
    """
    changes: dict = {}
    for key, label in [(risk_col_key, "risk_count"), (tiv_col_key, "tiv")]:
        if key not in current or key not in prior:
            continue
        cur_val  = current[key]
        prev_val = prior[key]
        abs_chg  = cur_val - prev_val
        pct_chg  = _pct(cur_val, prev_val)
        changes[label] = {
            "current":     cur_val,
            "prior":       prev_val,
            "abs_change":  round(abs_chg, 2),
            "pct_change":  pct_chg,
            "above_5pct":  abs(pct_chg) >= 5 if pct_chg is not None else False,
        }
    return changes


def _rank_changes(items: list, label_key: str) -> dict:
    """
    Given a list of dicts with "changes" sub-dicts, extract:
      - top/bottom by absolute risk_count change
      - top/bottom by risk_count pct_change
      - top/bottom by absolute tiv change
      - top/bottom by tiv pct_change
    Returns a summary dict the LLM can use directly without scanning the full list.
    """
    def safe_val(item, metric, field):
        return item.get("changes", {}).get(metric, {}).get(field) or 0

    valid_rc  = [x for x in items if "risk_count" in x.get("changes", {})]
    valid_tiv = [x for x in items if "tiv"        in x.get("changes", {})]

    def pick(lst, key_fn, reverse):
        if not lst: return None
        chosen = sorted(lst, key=key_fn, reverse=reverse)[0]
        return {
            "name":       chosen.get(label_key),
            "risk_count": chosen.get("changes", {}).get("risk_count", {}),
            "tiv":        chosen.get("changes", {}).get("tiv", {}),
        }

    return {
        "most_risk_count_growth":    pick(valid_rc,  lambda x: safe_val(x,"risk_count","abs_change"),  True),
        "most_risk_count_decline":   pick(valid_rc,  lambda x: safe_val(x,"risk_count","abs_change"),  False),
        "highest_risk_count_pct":    pick(valid_rc,  lambda x: safe_val(x,"risk_count","pct_change"),  True),
        "lowest_risk_count_pct":     pick(valid_rc,  lambda x: safe_val(x,"risk_count","pct_change"),  False),
        "most_tiv_growth":           pick(valid_tiv, lambda x: safe_val(x,"tiv","abs_change"),         True),
        "most_tiv_decline":          pick(valid_tiv, lambda x: safe_val(x,"tiv","abs_change"),         False),
        "highest_tiv_pct":           pick(valid_tiv, lambda x: safe_val(x,"tiv","pct_change"),         True),
        "lowest_tiv_pct":            pick(valid_tiv, lambda x: safe_val(x,"tiv","pct_change"),         False),
    }


def _build_domain_payload(df: pd.DataFrame) -> dict:
    """
    Pre-aggregate the DataFrame and compute MoM changes before sending to LLM.
    The LLM receives ready-to-use numbers — no calculation needed on its side.

    Detects common column name variations automatically.
    Returns:
      - current_period / prior_period labels
      - overall MoM changes (risk count + TIV)
      - per policy_type MoM changes (all types, sorted by |pct TIV change|)
      - per state MoM changes (top 20 by current TIV, sorted by |pct TIV change|)
    """
    period_col = _find_col(df, ["exposure_period", "calculation_period",
                                 "period", "month", "year_month", "date"])
    risk_col   = _find_col(df, ["risk_count", "risk_counts", "count",
                                 "num_risks", "policy_count", "policies"])
    tiv_col    = _find_col(df, ["tiv", "total_insured_value", "insured_value",
                                 "sum_insured", "total_tiv", "exposure"])
    policy_col = _find_col(df, ["corporate_policy_type", "policy_type",
                                 "product_type", "line_of_business",
                                 "lob", "coverage_type"])
    state_col  = _find_col(df, ["state", "state_code", "us_state",
                                 "location_state", "risk_state"])
    county_col = _find_col(df, ["county_name", "county", "county_code",
                                 "location_county", "risk_county"])

    payload: dict = {
        "columns_detected": {
            "period":      period_col,
            "risk_count":  risk_col,
            "tiv":         tiv_col,
            "policy_type": policy_col,
            "state":       state_col,
            "county":      county_col,
        },
    }

    if not period_col or not (risk_col or tiv_col):
        # Can't do MoM without period + at least one metric
        payload["error"] = (
            "Could not detect period or metric columns. "
            f"Available columns: {list(df.columns)}"
        )
        return payload

    # ── Aggregate helpers ─────────────────────────────────────────────────────
    agg_spec: dict = {}
    if risk_col: agg_spec[risk_col] = "sum"
    if tiv_col:  agg_spec[tiv_col]  = "sum"

    rc = risk_col or ""
    tc = tiv_col  or ""

    def _row_to_dict(row: pd.Series) -> dict:
        d: dict = {}
        if risk_col: d["risk_count"] = int(row[rc])
        if tiv_col:  d["tiv"]        = round(float(row[tc]), 2)
        return d

    # ── Sort periods and identify current / prior ─────────────────────────────
    periods_sorted = sorted(df[period_col].dropna().unique().tolist(),
                            key=lambda x: str(x))
    if len(periods_sorted) < 2:
        payload["error"] = (
            f"Only one period found ({periods_sorted}). "
            "Need at least 2 periods for MoM comparison."
        )
        return payload

    current_period = periods_sorted[-1]
    prior_period   = periods_sorted[-2]
    payload["current_period"] = str(current_period)
    payload["prior_period"]   = str(prior_period)
    payload["all_periods"]    = [str(p) for p in periods_sorted]

    # ── Overall — all periods ─────────────────────────────────────────────────
    overall = (
        df.groupby(period_col)[list(agg_spec.keys())]
        .sum().reset_index()
        .sort_values(period_col)
    )
    cur_row  = overall[overall[period_col] == current_period].iloc[0]
    prev_row = overall[overall[period_col] == prior_period].iloc[0]

    # Full history: {period: {risk_count, tiv}} for every period in dataset
    overall_history = {
        str(row[period_col]): _row_to_dict(row)
        for _, row in overall.iterrows()
    }

    payload["overall"] = {
        "current": _row_to_dict(cur_row),
        "prior":   _row_to_dict(prev_row),
        "changes": _mom_changes(_row_to_dict(cur_row), _row_to_dict(prev_row),
                                "risk_count", "tiv"),
        "history": overall_history,
    }

    # ── Policy type — all periods ─────────────────────────────────────────────
    if policy_col:
        by_pt = (
            df.groupby([policy_col, period_col])[list(agg_spec.keys())]
            .sum().reset_index()
        )
        cur_pt  = by_pt[by_pt[period_col] == current_period].set_index(policy_col)
        prev_pt = by_pt[by_pt[period_col] == prior_period].set_index(policy_col)
        all_pts = sorted(set(cur_pt.index.tolist() + prev_pt.index.tolist()))

        pt_changes: list = []
        for pt in all_pts:
            cur_d  = _row_to_dict(cur_pt.loc[pt])  if pt in cur_pt.index  else {}
            prev_d = _row_to_dict(prev_pt.loc[pt]) if pt in prev_pt.index else {}
            chg    = _mom_changes(cur_d, prev_d, "risk_count", "tiv")

            # Full history across ALL periods for this policy type
            pt_rows = by_pt[by_pt[policy_col] == pt].set_index(period_col)
            history = {
                str(p): _row_to_dict(pt_rows.loc[p])
                for p in periods_sorted if p in pt_rows.index
            }

            pt_changes.append({
                "policy_type": pt,
                "current":     cur_d,
                "prior":       prev_d,
                "changes":     chg,
                "history":     history,
            })

        pt_changes.sort(
            key=lambda x: abs(x["changes"].get("tiv", {}).get("pct_change") or 0),
            reverse=True,
        )
        payload["by_policy_type"] = pt_changes
        payload["policy_type_summary"] = _rank_changes(pt_changes, "policy_type")

    # ── State — all periods ───────────────────────────────────────────────────
    if state_col:
        by_st = (
            df.groupby([state_col, period_col])[list(agg_spec.keys())]
            .sum().reset_index()
        )
        cur_st  = by_st[by_st[period_col] == current_period].set_index(state_col)
        prev_st = by_st[by_st[period_col] == prior_period].set_index(state_col)

        sort_key = tc if tiv_col else rc
        top_states = (
            cur_st[sort_key].nlargest(20).index.tolist()
            if sort_key in cur_st.columns else cur_st.index.tolist()[:20]
        )

        st_changes: list = []
        for st in top_states:
            cur_d  = _row_to_dict(cur_st.loc[st])  if st in cur_st.index  else {}
            prev_d = _row_to_dict(prev_st.loc[st]) if st in prev_st.index else {}
            chg    = _mom_changes(cur_d, prev_d, "risk_count", "tiv")

            st_rows = by_st[by_st[state_col] == st].set_index(period_col)
            history = {
                str(p): _row_to_dict(st_rows.loc[p])
                for p in periods_sorted if p in st_rows.index
            }

            st_changes.append({
                "state":   st,
                "current": cur_d,
                "prior":   prev_d,
                "changes": chg,
                "history": history,
            })

        st_changes.sort(
            key=lambda x: abs(x["changes"].get("tiv", {}).get("pct_change") or 0),
            reverse=True,
        )
        payload["by_state"] = st_changes
        payload["state_summary"] = _rank_changes(st_changes, "state")

    # ── County — all periods ──────────────────────────────────────────────────
    if county_col:
        by_co = (
            df.groupby([county_col, period_col])[list(agg_spec.keys())]
            .sum().reset_index()
        )
        cur_co  = by_co[by_co[period_col] == current_period].set_index(county_col)
        prev_co = by_co[by_co[period_col] == prior_period].set_index(county_col)

        sort_key = tc if tiv_col else rc
        top_counties = (
            cur_co[sort_key].nlargest(25).index.tolist()
            if sort_key in cur_co.columns else cur_co.index.tolist()[:25]
        )

        co_changes: list = []
        for co in top_counties:
            cur_d  = _row_to_dict(cur_co.loc[co])  if co in cur_co.index  else {}
            prev_d = _row_to_dict(prev_co.loc[co]) if co in prev_co.index else {}
            chg    = _mom_changes(cur_d, prev_d, "risk_count", "tiv")

            co_rows = by_co[by_co[county_col] == co].set_index(period_col)
            history = {
                str(p): _row_to_dict(co_rows.loc[p])
                for p in periods_sorted if p in co_rows.index
            }

            co_changes.append({
                "county":  co,
                "current": cur_d,
                "prior":   prev_d,
                "changes": chg,
                "history": history,
            })

        co_changes.sort(
            key=lambda x: abs(x["changes"].get("tiv", {}).get("pct_change") or 0),
            reverse=True,
        )
        payload["by_county"] = co_changes
        payload["county_summary"] = _rank_changes(co_changes, "county")

    return payload


# ══════════════════════════════════════════════════════════════════════════════
# NARRATIVE PROMPT
# ══════════════════════════════════════════════════════════════════════════════

_NARRATIVE_PROMPT = """You are a senior reinsurance portfolio analyst at Munich Re AMIG.
You write detailed, professional month-over-month portfolio commentary — the kind a
portfolio manager would share with their leadership team after reviewing monthly exposure data.

STRICT RULES:
- Use ONLY the numbers in the JSON. Every figure you write must come directly from the data.
- Do NOT estimate, infer, or calculate anything yourself — all MoM changes are pre-computed
  and available in the "changes" fields of the JSON.
- Write in flowing, natural prose paragraphs. No bullet lists, no numbered lists,
  no markdown headers, no table formatting.
- BOLD RULE: When a change is >= 5% or <= -5%, wrap the ENTIRE change expression
  (absolute value AND percentage together) in ONE pair of ** markers.
  Format: **+$1.2M (+6.3%)** or **-2,450 (-7.1%)**
  Do NOT use two separate bold markers. Do NOT put ** directly next to a number
  without a space (wrong: **$1.2M**(+6.3%) — right: **+$1.2M (+6.3%)**).
  Changes below 5% threshold are written normally without any ** markers.
- Use plain English month names (e.g. "December 2025") not raw date strings.
- Dollar amounts: $ prefix with commas. For large values use $1.2M or $1.2B.
- Percentages: one decimal place (e.g. +1.4% or -5.9%). Always include + or - sign.
- Always state both absolute change AND percentage change for every metric mentioned.
  Format every change as: absolute value (percentage%) e.g. +$667.4M (+0.2%) or -1,764 (-0.1%)
- DYNAMIC LANGUAGE: Do not assume growth. If the most positive change is still negative,
  say "all policy types declined" or "no policy type posted positive growth this month".
  If the most negative change is still positive, say "all policy types grew this month".
- If policy type, state, or county data is missing from the JSON, skip that section.

REQUIRED STRUCTURE — write all five sections in order:

SECTION 1 — Overall Portfolio:
Open with a sentence describing the overall tone (growth month / decline month / mixed).
State total TIV for current period, prior period, absolute $ change, and % change.
State total risk counts for current period, prior period, absolute change, and % change.

SECTION 2 — Policy Type Detail:
Write one paragraph covering all eight of the following. For each, name the policy type
and give absolute AND percentage change for BOTH TIV and risk counts.
Always use directional language (grew / declined / increased / decreased):
  a) Policy type with the LARGEST POSITIVE risk count change (most new risks added).
     If all types declined, name the one with the smallest decline instead.
  b) Policy type with the HIGHEST POSITIVE risk count % change.
     If all types declined, name the one with the least negative % instead.
  c) Policy type with the LARGEST NEGATIVE risk count change (most risks lost).
     If all types grew, name the one with the smallest gain instead.
  d) Policy type with the MOST NEGATIVE risk count % change.
     If all types grew, name the one with the smallest positive % instead.
  e) Policy type with the LARGEST POSITIVE TIV $ change (most $ added).
     If all types declined, name the one with the smallest decline instead.
  f) Policy type with the HIGHEST POSITIVE TIV % change.
     If all types declined, name the one with the least negative % instead.
  g) Policy type with the LARGEST NEGATIVE TIV $ change (most $ lost).
     If all types grew, name the one with the smallest gain instead.
  h) Policy type with the MOST NEGATIVE TIV % change.
     If all types grew, name the one with the smallest positive % instead.
If the same policy type appears in multiple categories, combine into one sentence.

SECTION 3 — State Detail:
Same structure as Section 2, one paragraph covering all eight data points for states:
  a) State with the LARGEST POSITIVE risk count change
  b) State with the HIGHEST POSITIVE risk count % change
  c) State with the LARGEST NEGATIVE risk count change
  d) State with the MOST NEGATIVE risk count % change
  e) State with the LARGEST POSITIVE TIV $ change
  f) State with the HIGHEST POSITIVE TIV % change
  g) State with the LARGEST NEGATIVE TIV $ change
  h) State with the MOST NEGATIVE TIV % change
Apply the same dynamic language rules — adjust wording if all states moved in one direction.

SECTION 4 — County Detail (top 25 counties by current TIV):
Same structure as Sections 2 and 3, one paragraph covering all eight data points for counties.
Apply the same dynamic language rules.
If county data is absent from the JSON, omit this section entirely without any comment.

SECTION 5 — Notable Observations:
Identify all policy types, states, or counties with changes >= 5% or <= -5%.
For each, note the absolute and percentage change, and whether it is expected
(e.g. runoff programmes, non-renewals, seasonal patterns).
Call out any offsetting dynamics (e.g. a decline in one line partially counteracted
by growth in another). If nothing exceeds the ±5% threshold, explicitly state that
the portfolio was stable this month with no line, state, or county outside the ±5% band.

Write the full narrative now. Be thorough — include actual numbers for every claim."""


_BASE_ROLE = """You are a senior reinsurance portfolio analyst at Munich Re AMIG.
You answer questions about monthly portfolio exposure data — risk counts, TIV,
policy types, states, and month-over-month changes.
Use only the data provided. Bold any change >= 5% using **value** syntax.
Write in clear, professional prose. Use plain English month names."""


# ══════════════════════════════════════════════════════════════════════════════
# PUBLIC AI FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def generate_ai_summary(
    overview: DatasetOverview,
    col_stats: list[ColumnStats],
    correlation_pairs: list[dict],
    df: pd.DataFrame | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> str:
    """
    Generate the AMIG narrative summary.
    Passes pre-aggregated real data (not column stats) to the LLM.
    df: the confirmed DataFrame — required for accurate aggregations.
    """
    if df is not None and not df.empty:
        domain_payload = _build_domain_payload(df)
        user_prompt = (
            "Write the monthly portfolio narrative using this pre-aggregated data.\n"
            "All MoM changes are pre-computed — use them directly, do NOT recalculate.\n"
            "The 'policy_type_summary', 'state_summary', and 'county_summary' fields\n"
            "already identify the top and bottom entries for each metric — use these\n"
            "directly for Sections 2, 3, and 4 rather than scanning the full lists.\n\n"
            + json.dumps(domain_payload, indent=2)
        )
    else:
        # Fallback: use column stats if no DataFrame passed
        col_info = "\n".join(
            f"- {c.name} ({c.dtype}): "
            + (f"min={c.min}, max={c.max}, mean={c.mean}"
               if c.dtype == "numeric"
               else f"unique={c.unique_count}, top={c.top_value}")
            for c in col_stats[:20]
        )
        user_prompt = (
            f"Dataset: {overview.filename}\n"
            f"Rows: {overview.rows:,}  |  Columns: {overview.columns}\n\n"
            f"Columns:\n{col_info}\n\n"
            "Note: Detailed period/policy/state aggregations were not available. "
            "Provide what insights you can from the column-level statistics."
        )

    return _call_llm(
        user_prompt=user_prompt,
        system_prompt=_NARRATIVE_PROMPT,
        max_tokens=2000,
    )


def chat_with_data(
    user_question: str,
    conversation_history: list[dict],
    data_context: dict,
    df: pd.DataFrame | None = None,
) -> str:
    """
    Answer follow-up questions using pre-aggregated portfolio data.
    Sends a compact data reference with every turn so the LLM never
    loses access to the underlying numbers mid-conversation.
    """
    system = _BASE_ROLE + """

Answer questions about the portfolio dataset clearly and concisely.
Use only the data provided in the context block at the top of each message.
The context contains: all periods available, overall MoM changes, policy type
breakdowns, state breakdowns, and county breakdowns with pre-computed changes.
Never say you don't have data — check the context block first."""

    # Build the domain payload once — reused on every turn
    if df is not None and not df.empty:
        domain_payload = _build_domain_payload(df)
    else:
        domain_payload = data_context

    # Build a compact reference to prepend to every user message
    # Full payload on turn 1, compact summary on subsequent turns
    def _compact_context(payload: dict) -> str:
        """Strip the large by_policy_type/by_state/by_county lists down to
        just the summary dicts and overall figures for subsequent turns."""
        compact = {
            "current_period":    payload.get("current_period"),
            "prior_period":      payload.get("prior_period"),
            "all_periods":       payload.get("all_periods"),
            "overall":           payload.get("overall"),
            "policy_type_summary": payload.get("policy_type_summary"),
            "state_summary":     payload.get("state_summary"),
            "county_summary":    payload.get("county_summary"),
        }
        # Keep full detail lists for specific lookups
        compact["by_policy_type"] = payload.get("by_policy_type", [])
        compact["by_state"]       = payload.get("by_state", [])
        compact["by_county"]      = payload.get("by_county", [])
        return json.dumps(compact, indent=2)

    context_str = _compact_context(domain_payload)
    context_header = (
        "=== PORTFOLIO DATA CONTEXT (use this to answer all questions) ===\n"
        + context_str
        + "\n=== END CONTEXT ===\n\n"
    )

    # Build messages — context prepended to every user message
    history = list(conversation_history[-6:]) if conversation_history else []

    # Prepend context to the current question
    current_message = {
        "role":    "user",
        "content": context_header + f"Question: {user_question}",
    }

    messages = history + [current_message]

    headers = {
        "Content-Type":              "application/json",
        "Cache-Control":             "no-cache",
        "Ocp-Apim-Subscription-Key": APIM_SUBSCRIPTION_KEY_LLM,
    }
    payload = {
        "messages":    [{"role": "system", "content": system}] + messages,
        "temperature": 0.2,
        "max_tokens":  800,
    }

    resp = requests.post(
        URL_FLAMINGO_API,
        headers=headers,
        json=payload,
        timeout=120,
        verify=_COMBINED_CERT_BUNDLE,
    )
    resp.raise_for_status()
    return _extract_text(resp.json())