from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException
from sqlalchemy.orm import Session
import uuid
from api.dependencies import get_db_session
from models.schemas import BodyProfileCreate, BodyProfileResponse
from models.domain import BodyProfile
from services.profile_service import create_profile_and_trigger_avatar

router = APIRouter()

@router.get("/profile/{profile_id}")
async def get_profile(
    profile_id: str,
    db: Session = Depends(get_db_session)
):
    """
    Fetches a profile by ID, including the normalized_avatar_url.
    """
    profile = db.query(BodyProfile).filter(BodyProfile.id == profile_id).first()
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found")
    
    return {
        "id": profile.id,
        "normalized_avatar_url": profile.normalized_avatar_url,
        "uploaded_image_url": profile.uploaded_image_url,
    }

@router.post("/body-profile", response_model=BodyProfileResponse)
async def create_body_profile(
    height: float = Form(...),
    weight: float = Form(...),
    chest: float = Form(...),
    waist: float = Form(...),
    hips: float = Form(...),
    shoulder_type: str = Form(None),
    arm_type: str = Form(None),
    torso_type: str = Form(None),
    image: UploadFile = File(...),
    db: Session = Depends(get_db_session)
):
    """
    Creates a new body profile from user measurements and an uploaded image.
    Triggers an asynchronous avatar generation process.
    """
    profile_data = BodyProfileCreate(
        height=height,
        weight=weight,
        chest=chest,
        waist=waist,
        hips=hips,
        shoulder_type=shoulder_type,
        arm_type=arm_type,
        torso_type=torso_type
    )
    
    # Delegate logic to profile service
    try:
        profile_id, job_id, status = await create_profile_and_trigger_avatar(
            profile_data=profile_data,
            image=image,
            db=db
        )
        return BodyProfileResponse(profileId=profile_id, jobId=job_id, status=status)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
