from workers.celery_app import celery_app
from utils.database import SessionLocal
from models.domain import Job, JobStatus, BodyProfile
from ai.generator import generate_raw_avatar
from normalization.normalizer import run_normalization_pipeline
from rendering.fitting import apply_affine_warp
from rendering.blender import blend_garment_onto_avatar
from garments.database import get_garment_by_id
from services.storage_service import upload_local_file
import asyncio
import os
import httpx
import cv2
import logging

logger = logging.getLogger(__name__)

@celery_app.task(name="workers.tasks.generate_and_normalize_avatar_task")
def generate_and_normalize_avatar_task(profile_id: str, job_id: str):
    """
    Background Task: 
    1. Generates avatar via AI.
    2. Downloads and parses the raw result.
    3. Normalizes to 1024x2048 canonical representation mapping bounding anchors.
    4. Saves canonical asset for uniform database access.
    """
    db = SessionLocal()
    job = db.query(Job).filter(Job.id == job_id).first()
    profile = db.query(BodyProfile).filter(BodyProfile.id == profile_id).first()
    
    try:
        if not job or not profile:
            raise ValueError("Job or Profile missing")
        
        # 1. AI Generator Phase
        loop = asyncio.get_event_loop()
        raw_avatar_url = loop.run_until_complete(generate_raw_avatar(profile_id))
        
        raw_filepath = f"/tmp/{profile_id}_raw.png"
        if raw_avatar_url.startswith("http"):
            response = httpx.get(raw_avatar_url)
            response.raise_for_status()
            with open(raw_filepath, "wb") as f:
                f.write(response.content)
        
        # 2. Normalization Phase
        canonical_filepath = f"/tmp/{profile_id}_canonical.png"
        
        result = run_normalization_pipeline(
            raw_image_path=raw_filepath,
            output_path=canonical_filepath,
            height_cm=profile.height,
            weight_kg=profile.weight,
            chest_cm=profile.chest,
            waist_cm=profile.waist,
            hip_cm=profile.hips,
            debug=True,
        )
        
        # Upload to Cloudinary
        canonical_url = upload_local_file(canonical_filepath, prefix="canonical")
        logger.info(f"[Task] Cloudinary upload complete: {canonical_url}")
        
        # Save to DB
        profile.normalized_avatar_url = canonical_url
        job.status = JobStatus.COMPLETED
        job.result_url = canonical_url
        logger.info(f"[Task] Saving to DB: job.result_url = {canonical_url}")
        
        db.commit()
        logger.info(f"[Task] DB committed. Job {job_id} status={job.status}, result_url={job.result_url}")

    except Exception as e:
        if job:
            job.status = JobStatus.FAILED
            job.error_message = str(e)
            db.commit()
    finally:
        db.close()


@celery_app.task(name="workers.tasks.run_garment_fitting_task")
def run_garment_fitting_task(profile_id: str, garment_id: str, job_id: str):
    """
    Background Task:
    1. Downloads canonical 1024x2048 avatar.
    2. Downloads canonical 1024x2048 garment texture & metadata.
    3. Triggers Fitting -> applies Affine Warping mapping onto body limits.
    4. Triggers Rendering -> Blends shadow maps preserving borders.
    """
    db = SessionLocal()
    job = db.query(Job).filter(Job.id == job_id).first()
    
    try:
        profile = db.query(BodyProfile).filter(BodyProfile.id == profile_id).first()
        garment = get_garment_by_id(db, garment_id)
        
        if not profile or not garment:
            raise ValueError("Profile or Garment not found")
        
        if not profile.normalized_avatar_url:
            raise ValueError("Avatar has not been normalized yet")
            
        avatar_path = f"/tmp/{profile_id}_avatar.png"
        garment_path = f"/tmp/{garment_id}_garment.png"
        
        # Download Avatar
        if profile.normalized_avatar_url.startswith("http"):
            resp = httpx.get(profile.normalized_avatar_url)
            resp.raise_for_status()
            with open(avatar_path, "wb") as f:
                f.write(resp.content)
                
        # Download Garment
        if garment.texture_url.startswith("http"):
            resp = httpx.get(garment.texture_url)
            resp.raise_for_status()
            with open(garment_path, "wb") as f:
                f.write(resp.content)
        
        # Load images
        avatar_img = cv2.imread(avatar_path, cv2.IMREAD_UNCHANGED)
        garment_img = cv2.imread(garment_path, cv2.IMREAD_UNCHANGED)
        
        if avatar_img is None or garment_img is None:
            raise ValueError("Failed to load downloaded images")
        
        # Try-on Phase (Affine Warp)
        garment_source_anchors = [
            tuple(garment.anchors.get("shoulder_left", (350, 420))),
            tuple(garment.anchors.get("shoulder_right", (674, 420))),
            tuple(garment.anchors.get("waist_center", (512, 850)))
        ]
        target_avatar_anchors = [
            (350, 420),  # Left shoulder on canonical canvas
            (674, 420),  # Right shoulder on canonical canvas
            (512, 850)   # Waist center on canonical canvas
        ]
        
        warped_cloth = apply_affine_warp(garment_img, garment_source_anchors, target_avatar_anchors)
        
        # Final Composite Render Phase
        composite_img = blend_garment_onto_avatar(avatar_img, warped_cloth)
        
        composite_path = f"/tmp/{job_id}_tryon.png"
        cv2.imwrite(composite_path, composite_img)
        
        # Upload to Cloudinary
        tryon_url = upload_local_file(composite_path, prefix="tryon")
        
        job.status = JobStatus.COMPLETED
        job.result_url = tryon_url
        db.commit()
    except Exception as e:
        if job:
            job.status = JobStatus.FAILED
            job.error_message = str(e)
            db.commit()
    finally:
        db.close()
