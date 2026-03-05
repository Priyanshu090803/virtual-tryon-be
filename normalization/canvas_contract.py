"""
Canonical Canvas Contract
=========================
Defines the universal coordinate space for normalized avatars.

CORE INVARIANT:
    Feet (ankle baseline) define the global origin.
    All spatial constants are computed relative to the ankle position.
    Head position is a DERIVED value, never an input to any computation.

Resolution: 1024 × 2048 px (RGBA)

Geometric Layout:
    ┌─────────────── 1024 px ───────────────┐
    │           (derived head_y)             │  ← head lands here naturally
    │                 ↕                      │
    │          80% of canvas height          │  ← body window
    │                 ↕                      │
    │  ─── ─── ankle baseline ─── ─── ───   │  ← y = 0.92 × 2048 = 1884
    │                                        │
    └────────────────────────────────────────┘  y = 2048

    The body is scaled uniformly so its full height fits within
    BODY_HEIGHT_RATIO (80%) of the canvas, anchored at the ankle baseline.
    The head y-coordinate is wherever the scaled body naturally ends up.

Mathematical Transform (rigid body, no deformation):
    Normalized = Translation · Rotation · UniformScale · Avatar
"""

# ─────────────────────────────────────────────────────────────
# Canvas Dimensions
# ─────────────────────────────────────────────────────────────
CANVAS_WIDTH = 1024
CANVAS_HEIGHT = 2048

# ─────────────────────────────────────────────────────────────
# Global Origin: Ankle Baseline
# ─────────────────────────────────────────────────────────────
# Feet define the single fixed reference point for all avatars.
# Every avatar, regardless of height or body type, will have its
# ankles at exactly this Y-coordinate on the canonical canvas.
TARGET_ANKLE_Y_RATIO = 0.92
TARGET_ANKLE_Y = int(CANVAS_HEIGHT * TARGET_ANKLE_Y_RATIO)  # 1884 px

# ─────────────────────────────────────────────────────────────
# Body Window
# ─────────────────────────────────────────────────────────────
# The avatar body occupies 80% of the total canvas height.
# This determines the uniform scale factor.
# Head position is NOT defined here — it is derived:
#   head_y = TARGET_ANKLE_Y - (CANVAS_HEIGHT * BODY_HEIGHT_RATIO)
BODY_HEIGHT_RATIO = 0.80
TARGET_BODY_HEIGHT = int(CANVAS_HEIGHT * BODY_HEIGHT_RATIO)  # 1638 px

# ─────────────────────────────────────────────────────────────
# Horizontal Alignment
# ─────────────────────────────────────────────────────────────
# Spine/center axis — all avatars are centered on this x-coordinate.
TARGET_CENTER_X = CANVAS_WIDTH // 2  # 512 px

# ─────────────────────────────────────────────────────────────
# Rotation Correction
# ─────────────────────────────────────────────────────────────
# Maximum tilt angle (degrees) before correction is applied.
MAX_TILT_DEGREES = 5.0
# Minimum tilt angle below which we don't bother correcting.
MIN_TILT_DEGREES = 1.5

# ─────────────────────────────────────────────────────────────
# Mask Detection Thresholds
# ─────────────────────────────────────────────────────────────
ALPHA_THRESHOLD = 30           # Minimum alpha value to count as "body"
MIN_FOOT_ROW_WIDTH_RATIO = 0.02  # Minimum fraction of image width for a foot row
MORPH_KERNEL_SIZE = 5          # Morphological cleanup kernel

# ─────────────────────────────────────────────────────────────
# Debug
# ─────────────────────────────────────────────────────────────
DEBUG_OUTPUT_DIR = "/tmp/normalization_debug"

# ─────────────────────────────────────────────────────────────
# Reference Body Types (for coordinate space selection only)
# ─────────────────────────────────────────────────────────────
BODY_TYPES = ["slim", "athletic", "average", "heavy"]
