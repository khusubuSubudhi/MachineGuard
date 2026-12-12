from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    machine_id: str = Field(min_length=1, max_length=100)
    stored_filename: str = Field(min_length=1, max_length=255)


class MaintenanceRecommendation(BaseModel):
    fault_type: str | None = None
    severity: str
    action: str
    checks: list[str]


class AnalyzeResponse(BaseModel):
    analysis_id: int
    machine_id: str
    filename: str
    status: str
    predicted_fault: str
    fault_distribution: dict[str, float]
    average_confidence: float | None = None
    anomaly_rate: float
    mean_anomaly_score: float
    windows_analyzed: int
    top_features: list[dict[str, str | float]] = Field(default_factory=list)
    maintenance_recommendation: MaintenanceRecommendation
    disclaimer: str
