from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from api.dependencies import get_db_session
from models.schemas import JobResponse
from models.domain import Job

router = APIRouter()

@router.get("/job-status/{job_id}", response_model=JobResponse)
async def get_job_status(
    job_id: str,
    db: Session = Depends(get_db_session)
):
    """
    Polls the current status of an async job (avatar generation or try-on rendering).
    """
    job = db.query(Job).filter(Job.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    return job
