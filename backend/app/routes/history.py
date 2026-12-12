from fastapi import APIRouter, Query, HTTPException

from app.database.db import (
    get_history,
    get_analysis,
    delete_analysis
)

from app.schemas.responses import (
    HistoryResponse,
    AnalysisRecord,
    DeleteAnalysisResponse
)

router = APIRouter()


@router.get(
    "/api/history",
    response_model=HistoryResponse,
    summary="Get analysis history"
)
def analysis_history(
    machine_id: str | None = None,
    limit: int = Query(default=50, ge=1, le=100)
):
    records = get_history(machine_id, limit)

    return {
        "total": len(records),
        "history": records
    }


@router.get(
    "/api/history/{analysis_id}",
    response_model=AnalysisRecord,
    summary="Get an individual analysis"
)
def analysis_detail(analysis_id: int):

    record = get_analysis(analysis_id)

    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Analysis not found"
        )

    return record


@router.delete(
    "/api/history/{analysis_id}",
    response_model=DeleteAnalysisResponse,
    summary="Delete an analysis"
)
def remove_analysis(analysis_id: int):

    deleted = delete_analysis(analysis_id)

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Analysis not found"
        )

    return {
        "message": "Analysis deleted successfully",
        "analysis_id": analysis_id
    }
