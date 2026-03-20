from pydantic import BaseModel
from typing import Any

class ColumnStats(BaseModel):
    name: str
    dtype: str
    count: int
    missing: int
    missing_pct: float
    # Numeric only
    mean: float | None = None
    median: float | None = None
    std: float | None = None
    min: float | None = None
    max: float | None = None
    q25: float | None = None
    q75: float | None = None
    skewness: float | None = None
    kurtosis: float | None = None
    outlier_count: int | None = None
    # Categorical only
    unique_count: int | None = None
    top_value: str | None = None
    top_freq: int | None = None

class DatasetOverview(BaseModel):
    filename: str
    rows: int
    columns: int
    numeric_cols: list[str]
    categorical_cols: list[str]
    datetime_cols: list[str]
    missing_cells: int
    duplicate_rows: int

class AnalysisResult(BaseModel):
    session_id: str
    overview: DatasetOverview
    column_stats: list[ColumnStats]
    correlation_pairs: list[dict[str, Any]]
    ai_summary: str

class ReportRequest(BaseModel):
    session_id: str
