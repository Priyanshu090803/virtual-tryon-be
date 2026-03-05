import uuid
from sqlalchemy.orm import Session
from fastapi import UploadFile
from models.schemas import BodyProfileCreate
from models.domain import BodyProfile, Job, JobStatus
from services.storage_service import upload_image_to_storage
from workers.tasks import generate_and_normalize_avatar_task

async def create_profile_and_trigger_avatar(profile_data: BodyProfileCreate, image: UploadFile, db: Session) -> tuple[str, str, str]:
    """
    Handles the profile creation logic.
    1. Uploads original image.
    2. Saves profile data to DB.
    3. Triggers the async Celery task for avatar generation.
    Returns: (profile_id, status)
    """
    
    # 1. Upload the image to storage
    image_url = await upload_image_to_storage(image, prefix="profiles")
    
    # 2. Create Profile Record
    profile_id = f"prof_{uuid.uuid4()}"
    new_profile = BodyProfile(
        id=profile_id,
        height=profile_data.height,
        weight=profile_data.weight,
        chest=profile_data.chest,
        waist=profile_data.waist,
        hips=profile_data.hips,
        shoulder_type=profile_data.shoulder_type,
        arm_type=profile_data.arm_type,
        torso_type=profile_data.torso_type,
        uploaded_image_url=image_url
    )
    db.add(new_profile)
    
    # 3. Create a tracking Job record for Avatar Generation
    job_id = f"job_{uuid.uuid4()}"
    avatar_job = Job(
        id=job_id,
        profile_id=profile_id,
        type="avatar_generation",
        status=JobStatus.PROCESSING
    )
    db.add(avatar_job)
    
    # Commit transaction early so the worker can find it
    db.commit()
    
    # 4. Trigger Celery Task safely
    generate_and_normalize_avatar_task.delay(profile_id, job_id)
    
    return profile_id, job_id, "processing"
