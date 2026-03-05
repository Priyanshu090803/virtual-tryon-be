# Virtual Try-On Backend Architecture

This repository contains the complete scalable backend architecture for the AI Virtual Try-On Mobile Application. It provides APIs, processing logic, and generative AI async workflows designed for a production startup.

---

## High Level Pipeline

1. **Mobile App** sends user image and manual measurements (height, weight, body types) to `/api/body-profile`.
2. **API Gateway (FastAPI)** captures the request, saves profile metadata to PostgreSQL, uploads the raw image to S3/Cloudinary, and queues a background Celery task. Returns a tracking `profileId`.
3. **AI Avatar Generation (Celery Worker)** uses the Google AI / NanoBanana integration to generate a clean human dummy (neutral pose, white background).
4. **Avatar Normalization Engine** runs OpenCV scripts to mathematically crop, scale, and center the raw avatar into a predefined `1024x2048` canonical format.
5. **Garment Fitting Engine** starts when `/api/tryon` is hit. It pulls the normalized avatar and a pre-normalized garment, computes the bounding affine matrices based on anchor points (chest, shoulders), and warps the cloth texture.
6. **Rendering Engine** uses alpha blending, edge anti-aliasing, and grayscale shadow extraction to seamlessly merge the generated garment onto the body avatar.
7. Mobile app polls `/api/job-status/{id}` and eventually retrieves the final composite URL.

---

## Directory Structure

```text
backend/
├── api/                   # Router setups (profiles, tryon, jobs)
├── services/              # Business logic (DB creation, S3 mocks, orchestration)
├── ai/                    # GenAI API adapters (Google AI / NanoBanana configs)
├── normalization/         # OpenCV bounding and canonical scaling functions
├── garments/              # Garment metadata parsing and DB logic
├── rendering/             # OpenCV realistic blending and Affine Warping
├── workers/               # Celery Configuration and Async task definition
├── models/                # SQLAlchemy schemas and Pydantic validation
├── utils/                 # Database connectors and context setups
└── main.py                # FastAPI Application Entrypoint
```

---

## Canonical Canvas Contract (The Normalizer)

A fundamental challenge in Virtual Try-On is dynamic aspect ratios. To solve this, all generative models are coerced into one **Universal Coordinate Space** mapping inside `normalization/normalizer.py`.

### Mathematical Normalization Rules:
We define a reference canvas of `1024 x 2048`.
1. **Y-Axis Bounds**: The head top is anchored perfectly at `10%` of the canvas height (`y = 204`). The ankle baseline is anchored perfectly at `90%` of canvas height (`y = 1843`).
2. **X-Axis Centered**: The logical spine traverses the center `x = 512` coordinate.
3. Every avatar generated is mathematically clipped by tracking the alpha layer margins, converting the height ratio to match `TARGET_ANKLE_Y_RATIO - TARGET_HEAD_Y_RATIO = 80%`.
4. It is geometrically scaled and pasted into the canonical canvas.

Infinite garments can now share the exact same predefined bounding box matrices.

---

## Garment Fitting Engine

Defined in `rendering/fitting.py`.
Since the Avatar and Garment are both locked in the same canonical space, we use **Affine Transformations** to bend the texture cloth to physical proportions.

1. Source Anchors dynamically load from the Garment Database Metadata.
2. Target Anchors mathematically map to the scaled properties of the physical user via physical measurements (e.g. chest circumference alters width).
3. We execute `cv2.getAffineTransform(src_pts, dst_pts)` and `cv2.warpAffine` to map the texture accurately.

## Shadows and Blending

Defined in `rendering/blender.py`.

1. **Anti-aliasing**: Garment boundary edges are slightly blurred via `cv2.GaussianBlur` so it limits jagged pixels on the body.
2. **Shadow Preservation**: The avatar body base layer is converted to grayscale (`cv2.cvtColor(avatar_img, cv2.COLOR_BGRA2GRAY)`). Its shadowed musculature contours are extracted and alpha-multiplied over the garment texture, effectively wrapping lighting directly onto the 2D cloth composite.

---

## Setup & Run Local Flow

```bash
# Provide python environment and install requirements
pip install -r requirements.txt

# Start Redis locally (Requires Docker)
docker run -d -p 6379:6379 redis

# Start FastAPI backend (Port 8000)
uvicorn main:app --reload

# In a new terminal, start Celery Worker 
celery -A workers.celery_app worker --loglevel=info
```
