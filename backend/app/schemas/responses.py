from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class UploadValidation(BaseModel):
    columns: list[str]
    row_count: int
    column_count: int


class UploadResponse(BaseModel):
    message: str
    filename: str
    file_size: int
    validation: UploadValidation
    storage: str


class AnalysisRecord(BaseModel):
    id: int
    machine_id: str
    filename: str
    status: str | None = None
    predicted_fault: str | None = None
    fault_distribution: dict[str, float] = Field(default_factory=dict)
    average_confidence: float | None = None
    anomaly_rate: float | None = None
    mean_anomaly_score: float | None = None
    windows_analyzed: int | None = None
    maintenance_recommendation: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | str | None = None


class HistoryResponse(BaseModel):
    total: int
    history: list[AnalysisRecord]


class DeleteAnalysisResponse(BaseModel):
    message: str
    analysis_id: int
