"""
Feet Baseline Detector
======================
Detects the ankle baseline — the single most critical geometric anchor
in the entire normalization pipeline.

WHY FEET DEFINE THE ORIGIN:
    In a standing human pose, feet are the most spatially stable reference.
    Head position varies with posture, hair, and generation artifacts.
    Feet consistently mark the lowest body contact point.

    By anchoring all avatars to a fixed ankle Y-coordinate, we guarantee
    that garment anchor points (shoulders, chest, waist) fall into
    predictable vertical positions proportional to body height.

ALGORITHM:
    1. Scan the binary mask bottom-up, row by row.
    2. For each row, count the number of body pixels.
    3. The first row (from bottom) with a contiguous horizontal region
       wider than MIN_FOOT_ROW_WIDTH_RATIO × image_width is the ankle baseline.
    4. The topmost body pixel row is the head top.
    5. body_height_raw = ankle_y - head_top_y

OUTPUT:
    FeetDetectionResult dataclass containing:
        ankle_y_raw: int     — the raw pixel Y of ankle baseline
        head_top_y: int      — the raw pixel Y of topmost body pixel
        body_height_raw: int — full body height in raw pixels
        left_x: int          — leftmost body pixel X
        right_x: int         — rightmost body pixel X
"""

import numpy as np
import logging
from dataclasses import dataclass

from normalization.canvas_contract import MIN_FOOT_ROW_WIDTH_RATIO

logger = logging.getLogger(__name__)


class FeetNotDetectedError(Exception):
    """Raised when no valid foot baseline can be found in the mask."""
    pass


@dataclass
class FeetDetectionResult:
    """Result of feet baseline detection."""
    ankle_y_raw: int       # Y-coordinate of the ankle baseline (bottom of body)
    head_top_y: int        # Y-coordinate of the topmost body pixel
    body_height_raw: int   # ankle_y_raw - head_top_y
    left_x: int            # Leftmost body pixel X
    right_x: int           # Rightmost body pixel X
    body_center_x: int     # Horizontal center of the body


def detect_feet_baseline(
    mask: np.ndarray,
    min_foot_width_ratio: float = MIN_FOOT_ROW_WIDTH_RATIO,
) -> FeetDetectionResult:
    """
    Detect the ankle baseline by scanning the mask bottom-up.

    The ankle baseline is defined as the lowest row in the mask
    that contains a continuous horizontal region of body pixels
    wide enough to represent feet (not noise).

    Args:
        mask: Binary body mask (0/255), shape (H, W)
        min_foot_width_ratio: Minimum fraction of image width for valid foot row

    Returns:
        FeetDetectionResult with all geometric measurements

    Raises:
        FeetNotDetectedError: If no valid baseline found
    """
    h, w = mask.shape[:2]
    min_foot_width = int(w * min_foot_width_ratio)

    logger.info(f"[feet_detector] Scanning mask {w}×{h}, min foot width: {min_foot_width}px")

    # ─── Find overall bounding box first ─────────────────────
    y_indices, x_indices = np.where(mask > 0)

    if len(y_indices) == 0:
        raise FeetNotDetectedError("Mask is completely empty — no body detected.")

    head_top_y = int(np.min(y_indices))
    overall_bottom_y = int(np.max(y_indices))
    left_x = int(np.min(x_indices))
    right_x = int(np.max(x_indices))

    logger.info(
        f"[feet_detector] Raw bounding box: "
        f"top={head_top_y}, bottom={overall_bottom_y}, "
        f"left={left_x}, right={right_x}"
    )

    # ─── Bottom-up scan for ankle baseline ───────────────────
    # We scan from the bottom of the bounding box upward.
    # The ankle baseline is the lowest row where body pixels
    # form a contiguous region wider than our threshold.
    #
    # Why not just use overall_bottom_y?
    # Because the very bottom pixels might be scattered noise,
    # shadow artifacts, or single-pixel outliers. We need a
    # robust "first real body row" from the bottom.

    ankle_y_raw = None

    for y in range(overall_bottom_y, head_top_y, -1):
        row = mask[y, :]
        body_pixels = np.where(row > 0)[0]

        if len(body_pixels) == 0:
            continue

        # Check for a contiguous region
        # The width of the widest contiguous run of body pixels
        contiguous_width = _longest_contiguous_run(body_pixels)

        if contiguous_width >= min_foot_width:
            ankle_y_raw = y
            break

    if ankle_y_raw is None:
        # Fallback: use the overall bottom if no contiguous row found
        # This handles edge cases where feet are very narrow
        logger.warning(
            "[feet_detector] No contiguous foot row found. "
            f"Falling back to overall bottom: {overall_bottom_y}"
        )
        ankle_y_raw = overall_bottom_y

    # ─── Compute derived measurements ────────────────────────
    body_height_raw = ankle_y_raw - head_top_y
    body_center_x = (left_x + right_x) // 2

    if body_height_raw <= 0:
        raise FeetNotDetectedError(
            f"Invalid body height: ankle_y={ankle_y_raw}, head_top_y={head_top_y}. "
            "The image may not contain a full standing figure."
        )

    logger.info(
        f"[feet_detector] Results: "
        f"ankle_y={ankle_y_raw}, head_top_y={head_top_y}, "
        f"body_height={body_height_raw}px, center_x={body_center_x}"
    )

    return FeetDetectionResult(
        ankle_y_raw=ankle_y_raw,
        head_top_y=head_top_y,
        body_height_raw=body_height_raw,
        left_x=left_x,
        right_x=right_x,
        body_center_x=body_center_x,
    )


def _longest_contiguous_run(indices: np.ndarray) -> int:
    """
    Given a sorted array of pixel indices, find the length of the
    longest contiguous run (consecutive integers).

    Example:
        [3, 4, 5, 6, 10, 11, 12] → longest run = 4 (indices 3-6)

    This distinguishes real body regions (feet) from scattered noise pixels.
    """
    if len(indices) == 0:
        return 0

    # Compute differences between consecutive elements
    diffs = np.diff(indices)
    # Split into runs at gaps (where diff > 1)
    split_points = np.where(diffs > 1)[0]

    # Compute lengths of each run
    starts = np.concatenate([[0], split_points + 1])
    ends = np.concatenate([split_points + 1, [len(indices)]])
    run_lengths = ends - starts

    return int(np.max(run_lengths))
