"""
Body Mask Extraction Module
============================
Extracts a binary foreground mask from an AI-generated avatar image.

Two strategies:
    1. Alpha channel thresholding (preferred for RGBA images)
    2. Luminance-based segmentation (fallback for RGB images with dark backgrounds)

The mask is cleaned via morphological operations to remove speckle noise
and close small internal holes, producing a solid body silhouette.

Output:
    - Binary mask (np.ndarray, dtype=uint8, values 0 or 255)
    - RGBA image (converted if input was RGB)
"""

import cv2
import numpy as np
import logging

from normalization.canvas_contract import ALPHA_THRESHOLD, MORPH_KERNEL_SIZE

logger = logging.getLogger(__name__)


class BodyMaskExtractionError(Exception):
    """Raised when no valid body region can be detected."""
    pass


def extract_body_mask(
    image: np.ndarray,
    alpha_threshold: int = ALPHA_THRESHOLD,
    morph_kernel_size: int = MORPH_KERNEL_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract a binary body mask from an avatar image.

    Strategy:
        If the image has 4 channels (RGBA):
            mask = alpha_channel > alpha_threshold
        Else (RGB, dark background):
            Convert to grayscale → luminance threshold → mask

    Then apply morphological cleanup:
        - Close: fill small internal holes
        - Open: remove small noise blobs

    Args:
        image: Input image (BGR, BGRA, or RGBA from cv2.imread)
        alpha_threshold: Minimum alpha value to classify as foreground
        morph_kernel_size: Size of the morphological structuring element

    Returns:
        (mask, rgba_image)
        mask: Binary mask, 0 = background, 255 = body
        rgba_image: The image converted to 4-channel RGBA

    Raises:
        BodyMaskExtractionError: If no body pixels are detected
    """
    h, w = image.shape[:2]
    channels = image.shape[2] if len(image.shape) == 3 else 1

    logger.info(f"[body_mask] Input image: {w}×{h}, {channels} channels")

    # ─── Strategy 1: Alpha Channel ───────────────────────────
    if channels == 4:
        logger.info("[body_mask] Using alpha channel strategy")
        alpha = image[:, :, 3]
        mask = np.where(alpha > alpha_threshold, 255, 0).astype(np.uint8)
        rgba_image = image.copy()

    # ─── Strategy 2: Luminance Fallback (dark background) ────
    elif channels == 3:
        logger.info("[body_mask] No alpha channel — using luminance fallback")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Otsu's method automatically finds optimal threshold
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Convert to RGBA by adding a full-opacity alpha channel
        rgba_image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        # Set alpha based on mask
        rgba_image[:, :, 3] = mask

    else:
        raise BodyMaskExtractionError(
            f"Unsupported image format: {channels} channels"
        )

    # ─── Morphological Cleanup ───────────────────────────────
    # Structuring element for morphological operations
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size)
    )

    # Close: fills small holes inside the body silhouette
    # (e.g., gaps between fingers, texture artifacts)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Open: removes small isolated noise blobs outside the body
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # ─── Validation ──────────────────────────────────────────
    body_pixel_count = np.count_nonzero(mask)
    total_pixels = h * w
    body_coverage = body_pixel_count / total_pixels

    logger.info(
        f"[body_mask] Body pixels: {body_pixel_count} "
        f"({body_coverage*100:.1f}% of image)"
    )

    if body_pixel_count == 0:
        raise BodyMaskExtractionError(
            "No body pixels detected. Image may be fully transparent or fully dark."
        )

    # Sanity check: body should be at least 5% and at most 95% of image
    if body_coverage < 0.05:
        logger.warning(
            f"[body_mask] Very low body coverage ({body_coverage*100:.1f}%). "
            "Image may be mostly empty."
        )
    if body_coverage > 0.95:
        logger.warning(
            f"[body_mask] Very high body coverage ({body_coverage*100:.1f}%). "
            "Background removal may have failed."
        )

    return mask, rgba_image
