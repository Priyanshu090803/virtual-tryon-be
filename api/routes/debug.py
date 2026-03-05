from fastapi import APIRouter, UploadFile, File, Form
from fastapi.responses import FileResponse
import os
import uuid
from normalization.normalizer import run_normalization_pipeline

router = APIRouter()

@router.post("/debug/normalize")
async def debug_normalize_image(
    file: UploadFile = File(...),
    height_cm: float = Form(170.0),
    weight_kg: float = Form(70.0),
    chest_cm: float = Form(0.0),
    waist_cm: float = Form(0.0),
    hip_cm: float = Form(0.0),
):
    """
    Directly run the normalization pipeline on an uploaded image and return the result.
    Useful for testing the math from the Swagger UI without triggering background celery jobs.
    """
    # 1. Save uploaded file to temp path
    os.makedirs("/tmp/normalization_test", exist_ok=True)
    temp_input_path = f"/tmp/normalization_test/{uuid.uuid4()}_raw.png"
    temp_output_path = f"/tmp/normalization_test/{uuid.uuid4()}_normalized.png"
    
    with open(temp_input_path, "wb") as f:
        f.write(await file.read())
        
    # 2. Run normalization script
    try:
        result = run_normalization_pipeline(
            raw_image_path=temp_input_path,
            output_path=temp_output_path,
            height_cm=height_cm,
            weight_kg=weight_kg,
            chest_cm=chest_cm,
            waist_cm=waist_cm,
            hip_cm=hip_cm,
            debug=True # Keeps the step-by-step debug images in /tmp/normalization_debug/
        )
        
        # 3. Return the fully normalized image directly to the browser
        return FileResponse(
            temp_output_path, 
            media_type="image/png",
            headers={
                "X-Scale-Factor": str(result.scale_factor),
                "X-Derived-Head-Y": str(result.derived_head_y),
                "X-Rotation-Applied": str(result.rotation_applied),
                "X-Reference-Body-Type": result.reference_body_type
            }
        )
        
    except Exception as e:
        return {"error": str(e)}
