from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from api.dependencies import get_db_session
from models.schemas import TryOnRequest, TryOnResponse
from services.tryon_service import trigger_tryon_pipeline

router = APIRouter()

@router.post("/tryon", response_model=TryOnResponse)
async def create_tryon_job(
    request: TryOnRequest,
    db: Session = Depends(get_db_session)
):
    """
    Initiates the garment fitting pipeline for a given profile and garment.
    Triggers asynchronous fitting and rendering tasks.
    """
    try:
        job_id, status = await trigger_tryon_pipeline(request.profileId, request.garmentId, db)
        return TryOnResponse(jobId=job_id, status=status)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
