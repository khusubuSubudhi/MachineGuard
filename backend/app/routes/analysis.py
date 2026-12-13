import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException

from app.database.db import save_analysis
from app.schemas.prediction_schema import (
    AnalyzeRequest,
    AnalyzeResponse,
)
from app.services import file_handler
from app.services.ml_service import predict_csv

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/api/analyze",
    response_model=AnalyzeResponse,
    summary="Analyze uploaded vibration CSV",
    description="Runs ML fault detection on a previously uploaded CSV.",
)
def analyze_file(request: AnalyzeRequest):
    # Only accept a stored filename, never an arbitrary filesystem path.
    if Path(request.stored_filename).name != request.stored_filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid stored filename.",
        )

    storage_root = file_handler.STORAGE_DIR.resolve()
    csv_path = (storage_root / request.stored_filename).resolve()

    if csv_path.parent != storage_root or not csv_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Uploaded CSV file not found. Upload the file first.",
        )

    try:
        result = predict_csv(str(csv_path))

        recommendation = result["maintenance_recommendation"]

        analysis_data = {
            "machine_id": request.machine_id.strip(),
            "filename": request.stored_filename,
            "status": "completed",
            "predicted_fault": result["predicted_fault"],
            "fault_distribution": result["fault_distribution"],
            "average_confidence": result["confidence"],
            "anomaly_rate": result["anomaly_rate"],
            "mean_anomaly_score": result["average_anomaly_score"],
            "windows_analyzed": result["total_windows"],
            "top_features": result.get("top_features", []),
            "maintenance_recommendation": recommendation,
        }

        analysis_id = save_analysis(analysis_data)

        return {
            "analysis_id": analysis_id,
            "machine_id": analysis_data["machine_id"],
            "filename": analysis_data["filename"],
            "status": analysis_data["status"],
            "predicted_fault": result["predicted_fault"],
            "fault_distribution": result["fault_distribution"],
            "average_confidence": result["confidence"],
            "anomaly_rate": result["anomaly_rate"],
            "mean_anomaly_score": result["average_anomaly_score"],
            "windows_analyzed": result["total_windows"],
            "top_features": result.get("top_features", []),
            "maintenance_recommendation": recommendation,
            "disclaimer": result["disclaimer"],
        }

    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))

    except FileNotFoundError:
        logger.exception("ML model or inference file is missing.")
        raise HTTPException(
            status_code=503,
            detail="ML inference resources are unavailable.",
        )

    except Exception:
        logger.exception("Unexpected error during CSV analysis.")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during analysis.",
        )
