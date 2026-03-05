import math
import cv2
import numpy as np

def apply_affine_warp(garment_img, source_anchors, target_anchors):
    """
    Computes and applies an affine transformation to warp a garment 
    smoothly onto the target avatar body anchors.
    
    Args:
    garment_img: numpy array of the garment image (RGBA)
    source_anchors: list of (x,y) points on the garment
    target_anchors: list of (x,y) points on the avatar
    
    Returns:
    Warped garment image.
    """
    # Ensure points are numpy float32 arrays
    src_pts = np.array(source_anchors, dtype=np.float32)
    dst_pts = np.array(target_anchors, dtype=np.float32)
    
    # We need at least 3 points for affine transform (e.g. Left Shoulder, Right Shoulder, Waist)
    if len(src_pts) >= 3:
        # Get affine transform matrix
        matrix = cv2.getAffineTransform(src_pts[:3], dst_pts[:3])
        
        # Apply warp
        h, w = garment_img.shape[:2]
        warped_img = cv2.warpAffine(garment_img, matrix, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_TRANSPARENT)
        return warped_img
    else:
        raise ValueError("Need at least 3 anchor points for Affine Transformation")

def fit_garment_to_avatar(garment_path: str, user_measurements: dict, avatar_anchors: dict):
    """
    Fits the garment to the normalized avatar based on the user's physical constraints.
    """
    # 1. Load Garment Asset
    garment_img = cv2.imread(garment_path, cv2.IMREAD_UNCHANGED)
    
    # 2. Extract Garment Anchors (Simulated DB Load)
    # E.g. pulling from DB metadata: Garment(anchors={"shoulder_left": (350, 420), ...})
    # For simulation, assume the garment is already in canonical 1024x2048 space.
    garment_source_anchors = [
        (350, 420), # Left Shoulder
        (674, 420), # Right Shoulder
        (512, 850)  # Waist Center
    ]
    
    # Target avatar anchors (from pose detection context)
    target_avatar_anchors = [
        avatar_anchors.get("shoulder_left", (350, 420)),
        avatar_anchors.get("shoulder_right", (674, 420)),
        avatar_anchors.get("waist_center", (512, 850))
    ]
    
    # 3. Apply Warp Transformation
    warped_garment = apply_affine_warp(garment_img, garment_source_anchors, target_avatar_anchors)
    
    # 4. Optional: cloth deformation rules based on arm_type/torso_type could be coded here using Thin-Plate-Spline (TPS)
    
    return warped_garment
