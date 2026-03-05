"""
Cloud Storage Service — Cloudinary
====================================
Handles uploading and retrieving images via Cloudinary.

Usage:
    Uploaded images are organized into folders:
      - uploads/       → user selfies
      - raw_avatars/   → AI-generated raw avatars
      - canonical/     → normalized avatars (post-pipeline)
      - tryon_results/ → final try-on composites
"""

import os
import uuid
import cloudinary
import cloudinary.uploader
import cloudinary.api
from fastapi import UploadFile

# ─── Configure Cloudinary from .env ──────────────────────
cloudinary.config(
    cloud_name=os.getenv("CLOUDINARY_CLOUD_NAME"),
    api_key=os.getenv("CLOUDINARY_API_KEY"),
    api_secret=os.getenv("CLOUDINARY_API_SECRET"),
    secure=True,
)


async def upload_image_to_storage(image: UploadFile, prefix: str = "uploads") -> str:
    """
    Upload an image file to Cloudinary.

    Args:
        image: FastAPI UploadFile from the request
        prefix: Folder name in Cloudinary (e.g. 'uploads', 'raw_avatars')

    Returns:
        Public URL of the uploaded image
    """
    file_ext = image.filename.split('.')[-1] if '.' in image.filename else 'jpg'
    public_id = f"vt/{prefix}/{uuid.uuid4()}"

    contents = await image.read()

    result = cloudinary.uploader.upload(
        contents,
        public_id=public_id,
        resource_type="image",
        format=file_ext,
        overwrite=True,
    )

    return result["secure_url"]


def upload_local_file(file_path: str, prefix: str = "canonical") -> str:
    """
    Upload a local file (e.g. normalized avatar) to Cloudinary.

    Args:
        file_path: Absolute path to the local image file
        prefix: Folder name in Cloudinary

    Returns:
        Public URL of the uploaded image
    """
    public_id = f"vt/{prefix}/{uuid.uuid4()}"

    result = cloudinary.uploader.upload(
        file_path,
        public_id=public_id,
        resource_type="image",
        overwrite=True,
    )

    return result["secure_url"]


def get_signed_url(public_id: str) -> str:
    """
    Generate a signed/secure URL for a Cloudinary resource.

    Args:
        public_id: The Cloudinary public ID of the image

    Returns:
        Signed URL string
    """
    return cloudinary.utils.cloudinary_url(
        public_id,
        secure=True,
        sign_url=True,
    )[0]
