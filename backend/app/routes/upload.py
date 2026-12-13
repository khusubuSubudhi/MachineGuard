from fastapi import APIRouter, UploadFile, File, HTTPException

from app.services.file_handler import (
    validate_csv,
    save_file,
    MAX_FILE_SIZE
)

from app.schemas.responses import UploadResponse

router = APIRouter()


@router.post(
    "/api/upload",
    response_model=UploadResponse,
    summary="Upload vibration CSV",
    description="Uploads, validates and stores a vibration CSV file."
)
async def upload_file(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are currently supported"
        )

    contents = await file.read(MAX_FILE_SIZE + 1)

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the 10 MB size limit"
        )

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    try:
        validation_result = validate_csv(contents)
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    saved_file = save_file(contents)

    return {
        "message": "File uploaded and validated successfully",
        "filename": file.filename,
        "file_size": len(contents),
        "validation": validation_result,
        "storage": saved_file["stored_filename"]
    }
