from sqlalchemy import Column, Integer, String, Float, ForeignKey, DateTime, JSON, Enum
from sqlalchemy.sql import func
import enum
from utils.database import Base

class JobStatus(str, enum.Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

class BodyProfile(Base):
    __tablename__ = "profiles"

    id = Column(String, primary_key=True, index=True)
    height = Column(Float, nullable=False)
    weight = Column(Float, nullable=False)
    chest = Column(Float, nullable=False)
    waist = Column(Float, nullable=False)
    hips = Column(Float, nullable=False)
    shoulder_type = Column(String, nullable=True)
    arm_type = Column(String, nullable=True)
    torso_type = Column(String, nullable=True)
    
    # Store S3/Cloudinary URLs
    uploaded_image_url = Column(String, nullable=False)
    
    # Generated normalized avatar URL
    normalized_avatar_url = Column(String, nullable=True)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

class Job(Base):
    __tablename__ = "jobs"

    id = Column(String, primary_key=True, index=True)
    profile_id = Column(String, ForeignKey("profiles.id"), nullable=False)
    type = Column(String, nullable=False) # e.g., "avatar_generation", "tryon"
    status = Column(Enum(JobStatus), default=JobStatus.PENDING)
    result_url = Column(String, nullable=True) # Final try-on URL or avatar URL
    error_message = Column(String, nullable=True)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

class Garment(Base):
    __tablename__ = "garments"

    id = Column(String, primary_key=True, index=True)
    name = Column(String, nullable=False)
    texture_url = Column(String, nullable=False)
    mask_url = Column(String, nullable=False)
    
    # Anchors and scaling metadata JSON
    # e.g., {"chest_anchor": [x, y], "shoulder_left": [x, y], "scale_reference": 100}
    anchors = Column(JSON, nullable=False)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
