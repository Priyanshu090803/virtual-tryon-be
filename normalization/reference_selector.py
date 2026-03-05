"""
Reference Body Type Selector
=============================
Selects the closest reference dummy body type based on user measurements.

CRITICAL DESIGN CONSTRAINT:
    This module ONLY selects a coordinate space reference.
    It MUST NEVER morph, stretch, reshape, or deform the avatar.

    The avatar passes through normalization with IDENTICAL proportions
    before and after. Body width, fatness, muscle definition — everything
    is preserved exactly as the AI generated it.

PURPOSE:
    Reference dummies provide pre-computed anchor point positions
    (shoulders, chest, waist, hips) for downstream garment fitting.
    By selecting the closest body type, the fitting engine knows where
    to expect anatomical landmarks on the normalized canvas, enabling
    accurate garment placement without per-user landmark detection.

BODY TYPES:
    slim     — BMI < 20, narrow shoulders and hips
    athletic — BMI 20-24, wider shoulders relative to waist
    average  — BMI 20-27, balanced proportions
    heavy    — BMI > 27, wider waist and hips

REFERENCE DUMMIES:
    Each dummy is a pre-normalized avatar (1024×2048) with known
    anchor point coordinates. Stored in /reference_dummies/.
    These are NEVER applied to the user's avatar.
"""

import logging
from dataclasses import dataclass

from normalization.canvas_contract import BODY_TYPES, TARGET_ANKLE_Y, TARGET_BODY_HEIGHT

logger = logging.getLogger(__name__)


@dataclass
class ReferenceAnchorPoints:
    """
    Pre-computed anchor positions for a reference body type.
    All coordinates are in canonical canvas space (1024×2048).
    
    These are used DOWNSTREAM by the garment fitting engine.
    They do NOT influence the normalization pipeline.
    """
    body_type: str
    shoulder_left: tuple[int, int]
    shoulder_right: tuple[int, int]
    chest_center: tuple[int, int]
    waist_center: tuple[int, int]
    hips_center: tuple[int, int]
    neck_base: tuple[int, int]


# ─────────────────────────────────────────────────────────────
# Reference Anchor Database
# ─────────────────────────────────────────────────────────────
# Anchors are defined relative to ankle baseline and body height.
# ankle_y = TARGET_ANKLE_Y = 1884
# body_height = TARGET_BODY_HEIGHT = 1638
#
# Vertical positions are computed as:
#   anchor_y = ankle_y - (fraction_from_feet × body_height)
#
# Horizontal positions are symmetrical around center_x = 512
# ─────────────────────────────────────────────────────────────

def _compute_anchors(
    body_type: str,
    shoulder_width_ratio: float,    # Half-width of shoulders relative to body height
    waist_y_fraction: float,        # Waist position as fraction from feet
    chest_y_fraction: float,        # Chest position as fraction from feet
    hips_y_fraction: float,         # Hips position as fraction from feet
    shoulder_y_fraction: float,     # Shoulder position as fraction from feet
    neck_y_fraction: float,         # Neck position as fraction from feet
) -> ReferenceAnchorPoints:
    """Compute anchor points from proportional fractions."""
    ankle_y = TARGET_ANKLE_Y
    bh = TARGET_BODY_HEIGHT
    cx = 512  # Canvas center

    shoulder_half_w = int(bh * shoulder_width_ratio)

    return ReferenceAnchorPoints(
        body_type=body_type,
        shoulder_left=(cx - shoulder_half_w, ankle_y - int(bh * shoulder_y_fraction)),
        shoulder_right=(cx + shoulder_half_w, ankle_y - int(bh * shoulder_y_fraction)),
        chest_center=(cx, ankle_y - int(bh * chest_y_fraction)),
        waist_center=(cx, ankle_y - int(bh * waist_y_fraction)),
        hips_center=(cx, ankle_y - int(bh * hips_y_fraction)),
        neck_base=(cx, ankle_y - int(bh * neck_y_fraction)),
    )


# Pre-computed reference anchors for each body type
REFERENCE_ANCHORS: dict[str, ReferenceAnchorPoints] = {
    "slim": _compute_anchors(
        body_type="slim",
        shoulder_width_ratio=0.10,
        shoulder_y_fraction=0.82,
        neck_y_fraction=0.86,
        chest_y_fraction=0.72,
        waist_y_fraction=0.58,
        hips_y_fraction=0.48,
    ),
    "athletic": _compute_anchors(
        body_type="athletic",
        shoulder_width_ratio=0.12,
        shoulder_y_fraction=0.82,
        neck_y_fraction=0.86,
        chest_y_fraction=0.72,
        waist_y_fraction=0.57,
        hips_y_fraction=0.47,
    ),
    "average": _compute_anchors(
        body_type="average",
        shoulder_width_ratio=0.11,
        shoulder_y_fraction=0.82,
        neck_y_fraction=0.86,
        chest_y_fraction=0.71,
        waist_y_fraction=0.56,
        hips_y_fraction=0.47,
    ),
    "heavy": _compute_anchors(
        body_type="heavy",
        shoulder_width_ratio=0.12,
        shoulder_y_fraction=0.81,
        neck_y_fraction=0.85,
        chest_y_fraction=0.70,
        waist_y_fraction=0.55,
        hips_y_fraction=0.46,
    ),
}


def compute_bmi(height_cm: float, weight_kg: float) -> float:
    """
    Compute BMI (Body Mass Index).
    
    BMI = weight_kg / (height_m)²
    
    This is used as ONE signal for body type selection, not the sole determinant.
    """
    if height_cm <= 0 or weight_kg <= 0:
        return 22.0  # Default to average if invalid

    height_m = height_cm / 100.0
    return weight_kg / (height_m ** 2)


def select_reference_body_type(
    height_cm: float = 170.0,
    weight_kg: float = 70.0,
    chest_cm: float = 0.0,
    waist_cm: float = 0.0,
    hip_cm: float = 0.0,
) -> ReferenceAnchorPoints:
    """
    Select the closest reference body type based on user measurements.

    IMPORTANT: This returns anchor point metadata ONLY.
    It does NOT modify the avatar in any way.
    The avatar's proportions remain exactly as generated by AI.

    Selection logic:
        1. Compute BMI
        2. Compute waist-to-hip ratio (if available)
        3. Select body type based on combined signals

    Args:
        height_cm: User height in centimeters
        weight_kg: User weight in kilograms
        chest_cm: Chest circumference (optional, 0 = unknown)
        waist_cm: Waist circumference (optional, 0 = unknown)
        hip_cm: Hip circumference (optional, 0 = unknown)

    Returns:
        ReferenceAnchorPoints for the selected body type
    """
    bmi = compute_bmi(height_cm, weight_kg)

    # Waist-to-hip ratio as secondary signal
    whr = waist_cm / hip_cm if hip_cm > 0 and waist_cm > 0 else 0.0

    # Selection logic
    if bmi < 20:
        body_type = "slim"
    elif bmi < 24:
        # Distinguish athletic from average using waist-to-hip ratio
        if whr > 0 and whr < 0.78:
            body_type = "athletic"  # Narrow waist relative to hips
        else:
            body_type = "average"
    elif bmi < 27:
        body_type = "average"
    else:
        body_type = "heavy"

    logger.info(
        f"[reference_selector] BMI={bmi:.1f}, WHR={whr:.2f} "
        f"→ selected body type: '{body_type}'"
    )

    return REFERENCE_ANCHORS[body_type]
