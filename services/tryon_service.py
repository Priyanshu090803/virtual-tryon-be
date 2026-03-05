import uuid
import os
from sqlalchemy.orm import Session
from models.domain import Job, JobStatus
from workers.tasks import run_garment_fitting_task

async def trigger_tryon_pipeline(profile_id: str, garment_id: str, db: Session) -> tuple[str, str]:
    """
    Orchestrates the garment try-on logic via background worker.
    """
    # 1. Create a tracking Job record for Try-On
    job_id = f"job_{uuid.uuid4()}"
    tryon_job = Job(
        id=job_id,
        profile_id=profile_id,
        type="tryon",
        status=JobStatus.PROCESSING
    )
    db.add(tryon_job)
    db.commit()
    
    # 2. Trigger Celery Task safely
    run_garment_fitting_task.delay(profile_id, garment_id, job_id)
    
    return job_id, "processing"
