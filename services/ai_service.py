"""
ai_service.py Calls the internal Llama 3.3-70B endpoint via Munich Re's
APIM gateway to generate a narrative analysis from the computed statistics.

Required .env variables:
    URL_FLAMINGO_API          ---full APIM endpoint URL
    APIM_SUBSCRIPTION_KEY_LLM ---APIM subscription key
    CORPORATE_CERT_PATH       ---path to Munich Re root CA cert (plain path)
"""
import os
import ssl
import certifi
import warnings
import json
import time
import tempfile
import requests
from dotenv import load_dotenv
from pathlib import Path
from models.schemas import DatasetOverview, ColumnStats

warnings.filterwarnings("ignore")

env_path = Path(".") / ".env"
load_dotenv(dotenv_path=env_path)

# ── Environment variables ─────────────────────────────────────────────────────
URL_FLAMINGO_API           = os.getenv("URL_FLAMINGO_API")
APIM_SUBSCRIPTION_KEY_LLM = os.getenv("APIM_SUBSCRIPTION_KEY_LLM")
CORPORATE_CERT_PATH        = os.getenv("CORPORATE_CERT_PATH")

# ── Build a combined CA bundle once at import time ────────────────────────────
# requests.post(verify=...) needs a single .pem file path.
# We merge certifi's default bundle with the corporate root cert so both
# public and internal TLS certs are trusted.
def _build_combined_cert_bundle() -> str:
    """
    Merge certifi's default CA bundle with the corporate root cert into a
    single temporary .pem file. Returns the path to that file.
    Falls back to certifi alone if CORPORATE_CERT_PATH is missing or unreadable.
    """
    with open(certifi.where(), "r", encoding="utf-8") as f:
        certifi_bundle = f.read()

    corporate_cert = ""
    if CORPORATE_CERT_PATH and os.path.exists(CORPORATE_CERT_PATH):
        try:
            with open(CORPORATE_CERT_PATH, "r", encoding="utf-8") as f:
                corporate_cert = f.read()
        except Exception:
            pass  # fall back to certifi only

    combined = certifi_bundle + "\n" + corporate_cert

    # Write to a temp file that persists for the lifetime of the process
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".pem", delete=False, encoding="utf-8"
    )
    tmp.write(combined)
    tmp.flush()
    tmp.close()
    return tmp.name


_COMBINED_CERT_BUNDLE = _build_combined_cert_bundle()

# ── Prompts ───────────────────────────────────────────────────────────────────
_SYSTEM_PROMPT = """You are a senior data analyst. You receive structured JSON
containing dataset statistics and return a clear, professional narrative
analysis. Focus on:
1. Dataset quality (missing data, duplicates)
2. Key distributions and outliers in numeric columns
3. Notable correlations
4. Actionable recommendations
Keep the tone concise and business-friendly. Use plain paragraphs — no markdown."""


# ── Helpers ───────────────────────────────────────────────────────────────────
def build_stats_payload(
    overview: DatasetOverview,
    col_stats: list[ColumnStats],
    correlation_pairs: list[dict],
) -> str:
    payload = {
        "overview": overview.model_dump(),
        "column_statistics": [c.model_dump(exclude_none=True) for c in col_stats],
        "top_correlations": correlation_pairs,
    }
    return json.dumps(payload, indent=2)


def extract_llm_text(resp_json: dict) -> str:
    """Support common response shapes from OpenAI-compatible gateways."""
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
            if isinstance(v, dict) and "content" in v and isinstance(v["content"], str):
                return v["content"]
    return json.dumps(resp_json, indent=2)[:4000]


def call_internal_llm_apim(
    user_prompt: str,
    system_prompt: str = _SYSTEM_PROMPT,
    timeout_s: int = 60,
    max_retries: int = 2,
) -> str:
    """Send a prompt to the Munich Re APIM gateway and return the text response."""
    if not URL_FLAMINGO_API:
        raise ValueError("URL_FLAMINGO_API is not set in .env file.")
    if not APIM_SUBSCRIPTION_KEY_LLM:
        raise ValueError("APIM_SUBSCRIPTION_KEY_LLM is not set in .env file.")

    headers = {
        "Content-Type": "application/json",
        "Cache-Control": "no-cache",
        "Ocp-Apim-Subscription-Key": APIM_SUBSCRIPTION_KEY_LLM,
    }
    payload = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        "temperature": 0.2,
        "max_tokens":  800,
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
            content_type = resp.headers.get("Content-Type", "")
            if resp.status_code >= 400:
                raise requests.HTTPError(
                    f"HTTP {resp.status_code}. Body={resp.text[:1000]}",
                    response=resp,
                )
            
            if "application/json" not in content_type.lower():
                return resp.text
            return extract_llm_text(resp.json())

        except Exception as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(1.5 * (attempt + 1))
            else:
                raise RuntimeError(
                    f"LLM call failed after {max_retries} retries. Last error: {last_err}"
                ) from last_err


# ── Public function called by app.py ─────────────────────────────────────────
def generate_ai_summary(
    overview: DatasetOverview,
    col_stats: list[ColumnStats],
    correlation_pairs: list[dict],
    api_key: str | None = None,
    base_url: str | None = None,
) -> str:
    user_prompt = (
        "Please analyse the following dataset statistics and write a concise "
        "executive summary (3-5 paragraphs):\n\n"
        + build_stats_payload(overview, col_stats, correlation_pairs)
    )
    return call_internal_llm_apim(user_prompt)