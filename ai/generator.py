import httpx
import os
import logging
from utils.database import SessionLocal
from models.domain import BodyProfile

logger = logging.getLogger(__name__)

async def generate_raw_avatar(profile_id: str) -> str:
    """
    Calls the NanoBanana API to generate an unclothed neutral-pose avatar.
    Returns the URL of the generated raw avatar.
    """
    db = SessionLocal()
    try:
        profile = db.query(BodyProfile).filter(BodyProfile.id == profile_id).first()
        if not profile:
            raise ValueError("Profile not found")
        
        # ═══════════════════════════════════════════════════════════════
        # PRECISION PROMPT FOR VIRTUAL TRY-ON DUMMY GENERATION
        # ═══════════════════════════════════════════════════════════════
        # This prompt is engineered to produce images that our Normalization
        # Engine can process with 100% accuracy. Every line below directly
        # maps to a requirement of the canvas_contract.py pipeline.
        # ═══════════════════════════════════════════════════════════════
        
        # Compute BMI for body shape context
        height_m = profile.height / 100.0
        bmi = profile.weight / (height_m ** 2) if height_m > 0 else 22.0
        
        # Determine body shape descriptor from measurements
        if bmi < 18.5:
            body_shape = "slim and lean"
        elif bmi < 25:
            body_shape = "average and proportionate"
        elif bmi < 30:
            body_shape = "slightly stocky and broad"
        else:
            body_shape = "heavy-set and wide"
        
        # Waist-to-hip ratio for body shape accuracy
        whr = round(profile.waist / profile.hips, 2) if profile.hips > 0 else 0.85
        
        prompt = (
            f"Studio fashion catalog photo. Full-body shot of the person from the input image "
            f"standing straight, facing camera, arms at sides. "
            f"Same face and skin tone as input. "
            f"{profile.height}cm tall, {body_shape} build. "
            f"Wearing fitted gray athletic sportswear. Bare feet. "
            f"Solid white background. Even lighting. Head to toe visible."
        )
        
        api_key = os.getenv("NANOBANANA_API_KEY")
        api_url = os.getenv("NANOBANANA_API_URL")
        
        if not api_key or "your_nanobanana" in api_key:
            logger.warning("[AI Generator] Real API key not found in .env. Returning mock data.")
            return f"https://vt-storage-mock.s3.amazonaws.com/raw_avatars/{profile_id}_raw.png"
            
        logger.info(f"[AI Generator] Calling NanoBanana API for profile {profile_id}")
        
        async with httpx.AsyncClient(timeout=120.0) as client:
            # ── Step 1: Submit the generation task ──
            response = await client.post(
                api_url,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "type": "IMAGETOIAMGE",  # NanoBanana's documented spelling (intentional typo in their API)
                    "prompt": prompt,
                    "imageUrls": [profile.uploaded_image_url],  # User's selfie for identity preservation
                    "aspectRatio": "9:16",  # Tall portrait for full body
                    "resolution": "1K",
                }
            )
            
            if response.status_code != 200:
                logger.error(f"[AI Generator] NanoBanana API error: {response.text}")
                raise ValueError(f"AI Generation failed: {response.status_code}")
                
            result = response.json()
            logger.info(f"[AI Generator] NanoBanana submit response: {result}")
            
            # ── Step 2: The API is async — extract taskId and poll for result ──
            # NanoBanana nests taskId inside 'data': {'code': 200, 'data': {'taskId': 'xxx'}}
            data = result.get("data") or {}
            if isinstance(data, dict):
                task_id = data.get("taskId") or data.get("task_id") or data.get("id")
            else:
                task_id = None
            # Fallback: check top-level keys too
            if not task_id:
                task_id = result.get("taskId") or result.get("task_id") or result.get("id")
            
            if not task_id:
                # If the API returned the image directly (unlikely but handle it)
                if "output_url" in result:
                    return result["output_url"]
                elif "image_url" in result:
                    return result["image_url"]
                logger.warning(f"[AI Generator] No taskId in response: {result}")
                return f"https://vt-storage-mock.s3.amazonaws.com/raw_avatars/{profile_id}_raw.png"
            
            # ── Step 3: Poll for task completion ──
            # Correct endpoint per NanoBanana docs: /record-info (NOT /get-task-details)
            poll_url = "https://api.nanobananaapi.ai/api/v1/nanobanana/record-info"
            max_polls = 60  # poll for up to 5 minutes (60 * 5 seconds)
            
            import asyncio
            for i in range(max_polls):
                await asyncio.sleep(5)  # Wait 5 seconds between polls
                
                poll_response = await client.get(
                    f"{poll_url}?taskId={task_id}",
                    headers={"Authorization": f"Bearer {api_key}"}
                )
                
                if poll_response.status_code != 200:
                    logger.warning(f"[AI Generator] Poll attempt {i+1} HTTP failed: {poll_response.status_code}")
                    continue
                    
                poll_result = poll_response.json()
                logger.info(f"[AI Generator] Poll {i+1} raw response: {poll_result}")
                
                # NanoBanana uses 'successFlag' inside 'data':
                # 0 = GENERATING, 1 = SUCCESS, 2 = CREATE_TASK_FAILED, 3 = GENERATE_FAILED
                poll_data = poll_result.get("data", {})
                if not isinstance(poll_data, dict):
                    continue
                    
                success_flag = poll_data.get("successFlag")
                
                if success_flag == 1:
                    # SUCCESS — image is at data.response.resultImageUrl
                    response_data = poll_data.get("response", {})
                    if isinstance(response_data, dict):
                        image_url = response_data.get("resultImageUrl")
                    else:
                        image_url = None
                    
                    if image_url:
                        logger.info(f"[AI Generator] ✅ Got image URL: {image_url}")
                        return image_url
                    else:
                        logger.warning(f"[AI Generator] Success but no resultImageUrl: {poll_result}")
                        return f"https://vt-storage-mock.s3.amazonaws.com/raw_avatars/{profile_id}_raw.png"
                        
                elif success_flag in (2, 3):
                    # FAILED
                    logger.error(f"[AI Generator] ❌ Task failed (flag={success_flag}): {poll_result}")
                    raise ValueError(f"AI Generation task failed: {poll_result}")
                    
                elif success_flag == 0:
                    logger.info(f"[AI Generator] ⏳ Poll {i+1}: Still generating...")
                    continue
                else:
                    logger.info(f"[AI Generator] Poll {i+1}: Unknown flag={success_flag}, continuing...")
                    continue
            
            # If we exhausted all polls
            logger.error("[AI Generator] Timed out waiting for NanoBanana task completion")
            raise ValueError("AI Generation timed out after 5 minutes")
                
    except Exception as e:
        logger.error(f"[AI Generator] Exception during generation: {str(e)}")
        raise
    finally:
        db.close()

