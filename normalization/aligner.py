"""
Canvas Aligner Module
=====================
Places the scaled avatar onto the canonical canvas with two alignment rules:

1. FEET LOCK (Vertical):
    The avatar's ankle baseline is locked to TARGET_ANKLE_Y.
    Head position is derived naturally:
        head_y = TARGET_ANKLE_Y - scaled_body_height

2. HORIZONTAL CENTER (Horizontal):
    The body's center-x is translated to TARGET_CENTER_X (512px).

3. ROTATION CORRECTION (Optional):
    If significant torso tilt is detected, a small corrective rotation
    is applied around the body center. Only activated if |tilt| > MIN_TILT_DEGREES.

MATHEMATICAL TRANSFORM:
    This module implements the Translation (T) and Rotation (R) components of:
        Normalized = T · R · S · Avatar

    T = [[1, 0, tx],
         [0, 1, ty]]

    Where:
        tx = TARGET_CENTER_X - body_center_x_scaled
        ty = TARGET_ANKLE_Y - ankle_y_in_scaled_image
"""

import cv2
import numpy as np
import logging
from dataclasses import dataclass

from normalization.canvas_contract import (
    CANVAS_WIDTH,
    CANVAS_HEIGHT,
    TARGET_ANKLE_Y,
    TARGET_CENTER_X,
    MAX_TILT_DEGREES,
    MIN_TILT_DEGREES,
)

logger = logging.getLogger(__name__)


@dataclass
class AlignmentResult:
    """Result of canvas alignment."""
    canvas: np.ndarray           # Final 1024×2048 RGBA canvas
    x_offset: int                # Horizontal translation applied
    y_offset: int                # Vertical translation applied (top-left of pasted region)
    derived_head_y: int          # Where the head actually landed on canvas
    rotation_applied: float      # Rotation angle applied (degrees, 0 if none)


def align_to_canvas(
    scaled_image: np.ndarray,
    ankle_y_in_cropped: int,
    body_center_x: int,
    scale_factor: float,
    enable_rotation_correction: bool = True,
    mask: np.ndarray | None = None,
) -> AlignmentResult:
    """
    Place the scaled avatar onto the canonical 1024×2048 canvas.

    Alignment is computed STRICTLY from the ankle baseline:
        1. Ankle locks to TARGET_ANKLE_Y
        2. Center-x locks to TARGET_CENTER_X
        3. Head lands wherever the scaled body naturally ends

    Args:
        scaled_image: Uniformly scaled RGBA avatar
        ankle_y_in_cropped: Y-coordinate of ankle in the cropped+scaled image
        body_center_x: X-coordinate of body center in scaled image
        scale_factor: The uniform scale factor (for transforming coordinates)
        enable_rotation_correction: Whether to attempt tilt correction
        mask: Optional scaled mask for rotation detection

    Returns:
        AlignmentResult with the final canvas and placement metadata
    """
    scaled_h, scaled_w = scaled_image.shape[:2]

    logger.info(
        f"[aligner] Input: {scaled_w}×{scaled_h}, "
        f"ankle_y_in_cropped={ankle_y_in_cropped}, "
        f"body_center_x={body_center_x}"
    )

    # ─── Optional: Rotation Correction ───────────────────────
    rotation_angle = 0.0
    working_image = scaled_image

    if enable_rotation_correction and mask is not None:
        rotation_angle = _detect_tilt(mask)

        if abs(rotation_angle) > MIN_TILT_DEGREES:
            if abs(rotation_angle) <= MAX_TILT_DEGREES:
                logger.info(f"[aligner] Correcting tilt: {rotation_angle:.2f}°")
                center = (scaled_w // 2, scaled_h // 2)
                rot_matrix = cv2.getRotationMatrix2D(center, rotation_angle, 1.0)
                working_image = cv2.warpAffine(
                    scaled_image,
                    rot_matrix,
                    (scaled_w, scaled_h),
                    flags=cv2.INTER_LANCZOS4,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0, 0),
                )
            else:
                logger.warning(
                    f"[aligner] Tilt too large ({rotation_angle:.2f}°), "
                    f"exceeds MAX_TILT_DEGREES={MAX_TILT_DEGREES}°. "
                    "Skipping rotation correction."
                )
                rotation_angle = 0.0

    # ─── Compute Translation ─────────────────────────────────
    # VERTICAL: Lock ankle to TARGET_ANKLE_Y
    # The ankle in the scaled image is at ankle_y_in_cropped pixels
    # from the top of the scaled image.
    # We want that point to land at TARGET_ANKLE_Y on the canvas.
    # So the top of the scaled image goes at:
    y_offset = TARGET_ANKLE_Y - ankle_y_in_cropped

    # HORIZONTAL: Center body at TARGET_CENTER_X
    x_offset = TARGET_CENTER_X - body_center_x

    logger.info(
        f"[aligner] Translation: x_offset={x_offset}, y_offset={y_offset}"
    )

    # ─── Create Canvas and Paste ─────────────────────────────
    canvas = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 4), dtype=np.uint8)

    # Compute the paste region with boundary clamping
    # Source region (from scaled image)
    src_y_start = max(0, -y_offset)
    src_y_end = min(scaled_h, CANVAS_HEIGHT - y_offset)
    src_x_start = max(0, -x_offset)
    src_x_end = min(scaled_w, CANVAS_WIDTH - x_offset)

    # Destination region (on canvas)
    dst_y_start = max(0, y_offset)
    dst_y_end = dst_y_start + (src_y_end - src_y_start)
    dst_x_start = max(0, x_offset)
    dst_x_end = dst_x_start + (src_x_end - src_x_start)

    # Validate regions
    if (src_y_end > src_y_start and src_x_end > src_x_start and
            dst_y_end <= CANVAS_HEIGHT and dst_x_end <= CANVAS_WIDTH):
        canvas[dst_y_start:dst_y_end, dst_x_start:dst_x_end] = \
            working_image[src_y_start:src_y_end, src_x_start:src_x_end]
    else:
        logger.error(
            "[aligner] Region mismatch — avatar may extend beyond canvas. "
            f"src=({src_y_start}:{src_y_end}, {src_x_start}:{src_x_end}), "
            f"dst=({dst_y_start}:{dst_y_end}, {dst_x_start}:{dst_x_end})"
        )

    # ─── Derive head position ────────────────────────────────
    # Head naturally lands wherever it lands after uniform scaling + translation
    derived_head_y = y_offset  # Top of pasted region = top of head

    logger.info(
        f"[aligner] Canvas placement complete. "
        f"Head landed at y={derived_head_y}, "
        f"Ankle locked at y={TARGET_ANKLE_Y}"
    )

    return AlignmentResult(
        canvas=canvas,
        x_offset=x_offset,
        y_offset=y_offset,
        derived_head_y=derived_head_y,
        rotation_applied=rotation_angle,
    )


def _detect_tilt(mask: np.ndarray) -> float:
    """
    Detect body tilt by analyzing torso symmetry.

    Method:
        1. Take the middle 40% of the mask vertically (torso region)
        2. For each row, find left and right edges of body
        3. Compute center-x for top and bottom of torso
        4. Tilt angle = arctan((center_bottom_x - center_top_x) / torso_height)

    Returns:
        Tilt angle in degrees (positive = tilted right, negative = tilted left)
    """
    h, w = mask.shape[:2]

    # Torso region: middle 40% of body height
    torso_top = int(h * 0.25)
    torso_bottom = int(h * 0.65)
    torso_region = mask[torso_top:torso_bottom, :]

    if torso_region.size == 0:
        return 0.0

    # Find center-x at top and bottom of torso
    top_row = torso_region[0, :]
    bottom_row = torso_region[-1, :]

    top_pixels = np.where(top_row > 0)[0]
    bottom_pixels = np.where(bottom_row > 0)[0]

    if len(top_pixels) < 2 or len(bottom_pixels) < 2:
        return 0.0

    top_center = (top_pixels[0] + top_pixels[-1]) / 2
    bottom_center = (bottom_pixels[0] + bottom_pixels[-1]) / 2

    torso_height = torso_bottom - torso_top
    dx = bottom_center - top_center

    angle_rad = np.arctan2(dx, torso_height)
    angle_deg = np.degrees(angle_rad)

    logger.info(f"[aligner] Detected tilt: {angle_deg:.2f}° (dx={dx:.1f}px)")

    return float(angle_deg)
