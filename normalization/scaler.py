"""
Uniform Scaler Module
=====================
Computes and applies a single uniform scale factor to fit the avatar
into the canonical body height window.

CRITICAL DESIGN RULE:
    scale_factor = TARGET_BODY_HEIGHT / body_height_raw

    This is the ONLY scaling operation in the entire pipeline.
    Both X and Y are scaled by the IDENTICAL factor.
    
    The avatar's proportions (width-to-height ratio, limb lengths,
    body fatness, muscle definition) are mathematically guaranteed
    to remain unchanged because:

        new_width  = old_width  × s
        new_height = old_height × s

    where s is a single scalar. This is a similarity transform,
    which preserves all angles and ratios.

HEAD POSITION:
    Head position is NOT an input to this module.
    After scaling, the head will naturally land at:
        head_y_canvas = ankle_y_canvas - scaled_body_height
    
    This is computed by the aligner module downstream.

MATHEMATICAL TRANSFORM:
    S = [[s, 0],
         [0, s]]

    This is the Scale component of the rigid transform:
        Normalized = T · R · S · Avatar
"""

import cv2
import numpy as np
import logging
from dataclasses import dataclass

from normalization.canvas_contract import TARGET_BODY_HEIGHT

logger = logging.getLogger(__name__)


@dataclass
class ScaleResult:
    """Result of uniform scaling operation."""
    scaled_image: np.ndarray    # The uniformly scaled RGBA image
    scale_factor: float         # The uniform scale factor applied
    scaled_width: int           # New width after scaling
    scaled_height: int          # New height after scaling (should == TARGET_BODY_HEIGHT)
    original_width: int         # Original cropped body width
    original_height: int        # Original cropped body height


def compute_uniform_scale(
    body_height_raw: int,
    target_height: int = TARGET_BODY_HEIGHT,
) -> float:
    """
    Compute the uniform scale factor.

    This is pure math — no image manipulation.

    Formula:
        scale_factor = target_height / body_height_raw

    Args:
        body_height_raw: Height of the raw body in pixels (from feet detector)
        target_height: Target height in canonical canvas pixels

    Returns:
        scale_factor (float > 0)

    Raises:
        ValueError: If body_height_raw is zero or negative
    """
    if body_height_raw <= 0:
        raise ValueError(
            f"Cannot compute scale for body height {body_height_raw}. "
            "Must be positive."
        )

    scale_factor = target_height / body_height_raw

    logger.info(
        f"[scaler] Scale computation: "
        f"{body_height_raw}px → {target_height}px, "
        f"factor = {scale_factor:.4f}"
    )

    return scale_factor


def apply_uniform_scale(
    image: np.ndarray,
    scale_factor: float,
) -> ScaleResult:
    """
    Apply uniform scaling to the avatar image.

    INVARIANT: fx == fy == scale_factor
    This guarantees no aspect ratio distortion.

    Uses INTER_LANCZOS4 interpolation for highest quality downscaling
    and INTER_CUBIC for upscaling.

    Args:
        image: RGBA image to scale (numpy array)
        scale_factor: The uniform scale factor (from compute_uniform_scale)

    Returns:
        ScaleResult with scaled image and metadata
    """
    original_h, original_w = image.shape[:2]

    # Choose interpolation method based on scale direction
    if scale_factor < 1.0:
        # Downscaling: Lanczos gives best anti-aliasing
        interpolation = cv2.INTER_LANCZOS4
    else:
        # Upscaling: Cubic gives smoother results than linear
        interpolation = cv2.INTER_CUBIC

    # Apply UNIFORM scale — both axes get the same factor
    # This is the mathematical guarantee of no distortion
    scaled = cv2.resize(
        image,
        None,  # Let OpenCV compute dimensions from fx/fy
        fx=scale_factor,
        fy=scale_factor,
        interpolation=interpolation,
    )

    scaled_h, scaled_w = scaled.shape[:2]

    logger.info(
        f"[scaler] Applied uniform scale: "
        f"{original_w}×{original_h} → {scaled_w}×{scaled_h} "
        f"(factor={scale_factor:.4f})"
    )

    # Verify uniformity (sanity check)
    expected_w = int(round(original_w * scale_factor))
    expected_h = int(round(original_h * scale_factor))
    if abs(scaled_w - expected_w) > 1 or abs(scaled_h - expected_h) > 1:
        logger.warning(
            f"[scaler] Scale verification drift: "
            f"expected {expected_w}×{expected_h}, got {scaled_w}×{scaled_h}"
        )

    return ScaleResult(
        scaled_image=scaled,
        scale_factor=scale_factor,
        scaled_width=scaled_w,
        scaled_height=scaled_h,
        original_width=original_w,
        original_height=original_h,
    )
