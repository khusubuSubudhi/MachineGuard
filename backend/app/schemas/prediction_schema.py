
from pydantic import BaseModel, Field
from typing import Optional


class AnalyzeRequest(BaseModel):
    machine_id: str
    stored_filename: str
    sampling_rate: Optional[float] = Field(
        default=None,
        gt=0
    )


class MaintenanceRecommendation(BaseModel):
    priority: str
    actions: list[str]


class AnalyzeResponse(BaseModel):
    machine_id: str
    status: str
    predicted_fault: str
    fault_distribution: dict[str, float]
    average_confidence: float
    anomaly_rate: float
    mean_anomaly_score: float
    windows_analyzed: int
    maintenance_recommendation: MaintenanceRecommendation
