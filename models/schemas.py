from pydantic import BaseModel, HttpUrl, Field
from typing import Optional, Dict, List
from datetime import datetime
from models.domain import JobStatus

# Profile Schemas
class BodyProfileCreate(BaseModel):
    height: float = Field(..., gt=0, description="Height in cm")
    weight: float = Field(..., gt=0, description="Weight in kg")
    chest: float = Field(..., gt=0, description="Chest circumference in cm")
    waist: float = Field(..., gt=0, description="Waist circumference in cm")
    hips: float = Field(..., gt=0, description="Hips circumference in cm")
    shoulder_type: Optional[str] = None
    arm_type: Optional[str] = None
    torso_type: Optional[str] = None

class BodyProfileResponse(BaseModel):
    profileId: str
    jobId: str
    status: str

# Job Schemas
class JobResponse(BaseModel):
    id: str
    profile_id: str
    type: str
    status: JobStatus
    result_url: Optional[str] = None
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True

# TryOn Schemas
class TryOnRequest(BaseModel):
    profileId: str
    garmentId: str

class TryOnResponse(BaseModel):
    jobId: str
    status: str

# Garment Schemas
class GarmentResponse(BaseModel):
    id: str
    name: str
    texture_url: str
    mask_url: str
    anchors: Dict[str, List[float]]

    class Config:
        from_attributes = True
