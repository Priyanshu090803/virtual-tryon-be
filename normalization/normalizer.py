"""
Avatar Normalization Pipeline — Orchestrator
==============================================
Master module that chains all normalization sub-modules into a single
deterministic pipeline.

PIPELINE ORDER:
    1. Load image → convert to RGBA
    2. Extract body mask (body_mask.py)
    3. Detect feet baseline (feet_detector.py)
    4. Select reference body type (reference_selector.py)
    5. Compute uniform scale factor (scaler.py)
    6. Apply uniform scaling (scaler.py)
    7. Align to canonical canvas (aligner.py)
    8. Export normalized avatar

MATHEMATICAL GUARANTEE:
    The final transform applied to the avatar is:
        Normalized = Translation · Rotation · UniformScale · Avatar
    
    No deformation matrices. No independent axis scaling.
    Avatar proportions are IDENTICAL before and after normalization.

DEBUG MODE:
    When debug=True, intermediate images are written to
    /tmp/normalization_debug/ for visual inspection of each step.
"""

import cv2
import numpy as np
import os
import logging
from dataclasses import dataclass

from normalization.canvas_contract import (
    CANVAS_WIDTH,
    CANVAS_HEIGHT,
    DEBUG_OUTPUT_DIR,
)
from normalization.body_mask import extract_body_mask, BodyMaskExtractionError
from normalization.feet_detector import detect_feet_baseline, FeetNotDetectedError
from normalization.scaler import compute_uniform_scale, apply_uniform_scale
from normalization.aligner import align_to_canvas
from normalization.reference_selector import select_reference_body_type, ReferenceAnchorPoints

logger = logging.getLogger(__name__)


@dataclass
class NormalizationResult:
    """Complete result of the normalization pipeline."""
    output_path: str                          # Path to the normalized avatar image
    canvas_width: int                         # Always 1024
    canvas_height: int                        # Always 2048
    scale_factor: float                       # Uniform scale factor applied
    derived_head_y: int                       # Where head landed on canvas (derived, not dictated)
    ankle_y: int                              # Where ankles are locked (TARGET_ANKLE_Y)
    x_offset: int                             # Horizontal translation
    rotation_applied: float                   # Rotation correction in degrees
    reference_body_type: str                  # Selected reference body type
    reference_anchors: ReferenceAnchorPoints  # Anchor points for downstream fitting


class NormalizationError(Exception):
    """General normalization pipeline failure."""
    pass


def run_normalization_pipeline(
    raw_image_path: str,
    output_path: str,
    height_cm: float = 170.0,
    weight_kg: float = 70.0,
    chest_cm: float = 0.0,
    waist_cm: float = 0.0,
    hip_cm: float = 0.0,
    debug: bool = False,
) -> NormalizationResult:
    """
    Execute the full avatar normalization pipeline.

    Takes a raw AI-generated avatar and produces a normalized 1024×2048
    RGBA image where:
        ✅ Ankles are locked at TARGET_ANKLE_Y (1884px)
        ✅ Body is horizontally centered at x=512
        ✅ Body is uniformly scaled (no distortion)
        ✅ Head position is derived naturally
        ✅ Optional tilt correction applied

    Args:
        raw_image_path: Path to the raw avatar image
        output_path: Where to save the normalized result
        height_cm: User height (for reference body type selection)
        weight_kg: User weight (for reference body type selection)
        chest_cm: Chest circumference (optional)
        waist_cm: Waist circumference (optional)
        hip_cm: Hip circumference (optional)
        debug: If True, save intermediate images to DEBUG_OUTPUT_DIR

    Returns:
        NormalizationResult with all metadata

    Raises:
        NormalizationError: If any pipeline step fails
    """
    logger.info(f"[normalizer] ═══ Starting normalization pipeline ═══")
    logger.info(f"[normalizer] Input: {raw_image_path}")
    logger.info(f"[normalizer] Output: {output_path}")

    if debug:
        os.makedirs(DEBUG_OUTPUT_DIR, exist_ok=True)
        logger.info(f"[normalizer] Debug mode ON → {DEBUG_OUTPUT_DIR}")

    # ═══════════════════════════════════════════════════════════
    # STEP 1: Load Image
    # ═══════════════════════════════════════════════════════════
    logger.info("[normalizer] STEP 1: Loading image")
    
    img = cv2.imread(raw_image_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise NormalizationError(f"Cannot load image: {raw_image_path}")

    # Convert to RGBA if needed
    channels = img.shape[2] if len(img.shape) == 3 else 1
    if channels == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    elif channels == 1:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)

    logger.info(f"[normalizer] Loaded: {img.shape[1]}×{img.shape[0]}, {img.shape[2]}ch")

    if debug:
        cv2.imwrite(os.path.join(DEBUG_OUTPUT_DIR, "01_loaded.png"), img)

    # ═══════════════════════════════════════════════════════════
    # STEP 2: Extract Body Mask
    # ═══════════════════════════════════════════════════════════
    logger.info("[normalizer] STEP 2: Extracting body mask")

    try:
        mask, rgba_image = extract_body_mask(img)
    except BodyMaskExtractionError as e:
        raise NormalizationError(f"Body mask extraction failed: {e}")

    if debug:
        cv2.imwrite(os.path.join(DEBUG_OUTPUT_DIR, "02_mask.png"), mask)

    # ═══════════════════════════════════════════════════════════
    # STEP 3: Detect Feet Baseline
    # ═══════════════════════════════════════════════════════════
    logger.info("[normalizer] STEP 3: Detecting feet baseline")

    try:
        feet = detect_feet_baseline(mask)
    except FeetNotDetectedError as e:
        raise NormalizationError(f"Feet detection failed: {e}")

    logger.info(
        f"[normalizer] Feet detected: ankle_y={feet.ankle_y_raw}, "
        f"head_top_y={feet.head_top_y}, body_height={feet.body_height_raw}px"
    )

    if debug:
        debug_feet = cv2.cvtColor(mask.copy(), cv2.COLOR_GRAY2BGR)
        cv2.line(debug_feet, (0, feet.ankle_y_raw), (debug_feet.shape[1], feet.ankle_y_raw), (0, 0, 255), 2)
        cv2.line(debug_feet, (0, feet.head_top_y), (debug_feet.shape[1], feet.head_top_y), (0, 255, 0), 2)
        cv2.circle(debug_feet, (feet.body_center_x, feet.ankle_y_raw), 8, (255, 0, 0), -1)
        cv2.imwrite(os.path.join(DEBUG_OUTPUT_DIR, "03_feet_detected.png"), debug_feet)

    # ═══════════════════════════════════════════════════════════
    # STEP 4: Crop to Body Region
    # ═══════════════════════════════════════════════════════════
    logger.info("[normalizer] STEP 4: Cropping to body region")

    cropped = rgba_image[
        feet.head_top_y : feet.ankle_y_raw + 1,
        feet.left_x : feet.right_x + 1,
    ]
    cropped_mask = mask[
        feet.head_top_y : feet.ankle_y_raw + 1,
        feet.left_x : feet.right_x + 1,
    ]

    # Ankle position within cropped image
    ankle_y_in_cropped = feet.ankle_y_raw - feet.head_top_y
    # Body center within cropped image
    center_x_in_cropped = feet.body_center_x - feet.left_x

    logger.info(
        f"[normalizer] Cropped: {cropped.shape[1]}×{cropped.shape[0]}, "
        f"ankle_in_crop={ankle_y_in_cropped}"
    )

    if debug:
        cv2.imwrite(os.path.join(DEBUG_OUTPUT_DIR, "04_cropped.png"), cropped)

    # ═══════════════════════════════════════════════════════════
    # STEP 5: Select Reference Body Type
    # ═══════════════════════════════════════════════════════════
    logger.info("[normalizer] STEP 5: Selecting reference body type")

    reference = select_reference_body_type(
        height_cm=height_cm,
        weight_kg=weight_kg,
        chest_cm=chest_cm,
        waist_cm=waist_cm,
        hip_cm=hip_cm,
    )

    logger.info(f"[normalizer] Reference body type: {reference.body_type}")

    # ═══════════════════════════════════════════════════════════
    # STEP 6: Compute and Apply Uniform Scale
    # ═══════════════════════════════════════════════════════════
    logger.info("[normalizer] STEP 6: Computing uniform scale factor")

    scale_factor = compute_uniform_scale(feet.body_height_raw)
    scale_result = apply_uniform_scale(cropped, scale_factor)

    # Scale the ankle position and center-x within the scaled image
    scaled_ankle_y = int(ankle_y_in_cropped * scale_factor)
    scaled_center_x = int(center_x_in_cropped * scale_factor)

    logger.info(
        f"[normalizer] Scaled: factor={scale_factor:.4f}, "
        f"ankle_in_scaled={scaled_ankle_y}, center_in_scaled={scaled_center_x}"
    )

    if debug:
        cv2.imwrite(os.path.join(DEBUG_OUTPUT_DIR, "05_scaled.png"), scale_result.scaled_image)

    # Also scale the mask for rotation detection
    scaled_mask = cv2.resize(
        cropped_mask, None,
        fx=scale_factor, fy=scale_factor,
        interpolation=cv2.INTER_NEAREST,
    )

    # ═══════════════════════════════════════════════════════════
    # STEP 7-9: Align to Canonical Canvas
    # ═══════════════════════════════════════════════════════════
    logger.info("[normalizer] STEP 7-9: Aligning to canonical canvas")

    alignment = align_to_canvas(
        scaled_image=scale_result.scaled_image,
        ankle_y_in_cropped=scaled_ankle_y,
        body_center_x=scaled_center_x,
        scale_factor=scale_factor,
        enable_rotation_correction=True,
        mask=scaled_mask,
    )

    if debug:
        # Draw reference lines on debug canvas
        debug_canvas = cv2.cvtColor(alignment.canvas[:, :, :3].copy(), cv2.COLOR_BGR2RGB)
        # Ankle baseline
        cv2.line(debug_canvas, (0, 1884), (1024, 1884), (255, 0, 0), 2)
        # Center vertical
        cv2.line(debug_canvas, (512, 0), (512, 2048), (0, 255, 0), 1)
        # Head line
        cv2.line(debug_canvas, (0, alignment.derived_head_y), (1024, alignment.derived_head_y), (0, 0, 255), 2)
        cv2.imwrite(os.path.join(DEBUG_OUTPUT_DIR, "06_aligned_debug.png"), debug_canvas)

    # ═══════════════════════════════════════════════════════════
    # STEP 10: Export
    # ═══════════════════════════════════════════════════════════
    logger.info("[normalizer] STEP 10: Exporting normalized avatar")

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    cv2.imwrite(output_path, alignment.canvas)

    if debug:
        cv2.imwrite(os.path.join(DEBUG_OUTPUT_DIR, "07_final.png"), alignment.canvas)

    logger.info(f"[normalizer] ═══ Pipeline complete ═══")
    logger.info(
        f"[normalizer] Scale={scale_factor:.4f}, "
        f"Head(derived)=y{alignment.derived_head_y}, "
        f"Ankle(locked)=y1884, "
        f"Rotation={alignment.rotation_applied:.2f}°"
    )

    return NormalizationResult(
        output_path=output_path,
        canvas_width=CANVAS_WIDTH,
        canvas_height=CANVAS_HEIGHT,
        scale_factor=scale_factor,
        derived_head_y=alignment.derived_head_y,
        ankle_y=1884,
        x_offset=alignment.x_offset,
        rotation_applied=alignment.rotation_applied,
        reference_body_type=reference.body_type,
        reference_anchors=reference,
    )
