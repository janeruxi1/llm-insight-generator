"""
db_service.py – Oracle database connectivity via python-oracledb (thick mode).
Uses oracledb.makedsn() to build the connection string.
All credentials are read from .env — nothing is passed from the UI.

Required .env variables:
    DB_HOST           – Oracle server hostname or IP 
    DB_PORT           – Oracle listener port        
    DB_SERVICE        – Oracle service name or SID   
    DB_USER           – Oracle username
    DB_PASSWORD       – Oracle password
    DB_SCHEMA         – Default schema (optional, used in table helpers)
    DB_USE_SID        – 'true' to connect via SID instead of service name
    ORACLE_CLIENT_DIR – Path to Instant Client (leave blank = system PATH)
"""
import os
import pandas as pd
import oracledb
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(dotenv_path=Path(".") / ".env")

# ── Environment variables ─────────────────────────────────────────────────────
DB_HOST           = os.getenv("DB_HOST_TEST", "")
DB_PORT           = os.getenv("DB_PORT", "1521")
DB_SERVICE        = os.getenv("DB_SERVICE_TEST", "")
DB_USER           = os.getenv("DB_USER", "")
DB_PASSWORD       = os.getenv("DB_PASSWORD_TEST", "")
DB_SCHEMA         = os.getenv("DB_SCHEMA_TEST", "")
DB_USE_SID        = os.getenv("DB_USE_SID", "false").lower() == "true"
ORACLE_CLIENT_DIR = os.getenv("ORACLE_CLIENT_DIR", "")

# ── Thick mode — initialised once per process ─────────────────────────────────
_THICK_INITIALISED = False


def _init_thick_mode() -> None:
    global _THICK_INITIALISED
    if _THICK_INITIALISED:
        return
    try:
        if ORACLE_CLIENT_DIR:
            oracledb.init_oracle_client(lib_dir=ORACLE_CLIENT_DIR)
        else:
            oracledb.init_oracle_client()  # uses Oracle Client on system PATH
        _THICK_INITIALISED = True
    except Exception as e:
        raise RuntimeError(f"Could not initialise Oracle Client: {e}")


# ── DSN builder ───────────────────────────────────────────────────────────────
def _build_dsn(use_sid: bool = False) -> str:
    if use_sid:
        return oracledb.makedsn(DB_HOST, int(DB_PORT), sid=DB_SERVICE)
    return oracledb.makedsn(DB_HOST, int(DB_PORT), service_name=DB_SERVICE)


# ── Connection ────────────────────────────────────────────────────────────────
def get_connection() -> oracledb.Connection:
    """
    Open and return an oracledb connection.
    All credentials are read from .env.
    Tries service_name first, falls back to SID if DB_USE_SID=true.
    """
    if not DB_HOST:
        raise ValueError("DB_HOST is not set in .env")
    if not DB_SERVICE:
        raise ValueError("DB_SERVICE is not set in .env")
    if not DB_USER:
        raise ValueError("DB_USER is not set in .env")
    if not DB_PASSWORD:
        raise ValueError("DB_PASSWORD is not set in .env")

    _init_thick_mode()
    dsn = _build_dsn(use_sid=DB_USE_SID)
    return oracledb.connect(user=DB_USER, password=DB_PASSWORD, dsn=dsn)


# ── Connection test ───────────────────────────────────────────────────────────
def test_connection() -> tuple[bool, str]:
    # Try service_name mode
    e1_msg = ""
    try:
        _init_thick_mode()
        dsn  = oracledb.makedsn(DB_HOST, int(DB_PORT), service_name=DB_SERVICE)
        conn = oracledb.connect(user=DB_USER, password=DB_PASSWORD, dsn=dsn)
        conn.cursor().execute("SELECT 1 FROM DUAL")
        conn.close()
        return True, f"✅ Connected to {DB_HOST}:{DB_PORT}/{DB_SERVICE} (service name mode)"
    except Exception as e1:
        e1_msg = str(e1)

    # Fall back to SID mode
    try:
        dsn  = oracledb.makedsn(DB_HOST, int(DB_PORT), sid=DB_SERVICE)
        conn = oracledb.connect(user=DB_USER, password=DB_PASSWORD, dsn=dsn)
        conn.cursor().execute("SELECT 1 FROM DUAL")
        conn.close()
        return True, (
            f"✅ Connected to {DB_HOST}:{DB_PORT}/{DB_SERVICE} (SID mode) "
            f"— add DB_USE_SID=true to .env"
        )
    except Exception as e2:
        return False, (
            f"❌ Connection failed for {DB_HOST}:{DB_PORT}/{DB_SERVICE}\n"
            f"Service name error: {e1_msg}\n"
            f"SID error: {e2}"
        )

# ── Query execution ───────────────────────────────────────────────────────────
def run_query(sql: str, max_rows: int = 500_000) -> pd.DataFrame:
    """
    Execute a SELECT query and return results as a DataFrame.
    All credentials come from .env.
    """
    sql = sql.strip().rstrip(";")
    if not sql:
        raise ValueError("SQL query is empty.")

    conn = get_connection()
    try:
        df = pd.read_sql(sql, conn)
    finally:
        conn.close()

    if len(df) > max_rows:
        raise ValueError(
            f"Query returned {len(df):,} rows which exceeds the "
            f"{max_rows:,} row limit. Add a WHERE clause or ROWNUM filter."
        )
    return df