import cv2
import numpy as np

def blend_garment_onto_avatar(avatar_img, warped_garment_img):
    """
    Fuses the warped garment texture onto the avatar smoothly.
    Preserves lighting shadows and edge boundaries.
    """
    # Ensure both are same size (Canonical 1024x2048)
    if avatar_img.shape != warped_garment_img.shape:
        raise ValueError("Avatar and Garment must be the same canonical dimensions.")
    
    # Extract alpha masks
    avatar_alpha = avatar_img[:, :, 3] / 255.0
    garment_alpha = warped_garment_img[:, :, 3] / 255.0
    
    # 1. Edge Smoothing (Anti-aliasing the garment edges)
    garment_alpha_blur = cv2.GaussianBlur(garment_alpha, (3, 3), 0)
    
    # 2. Extract RGB channels
    avatar_rgb = avatar_img[:, :, :3]
    garment_rgb = warped_garment_img[:, :, :3]

    # Pre-allocate output
    composite = np.zeros_like(avatar_rgb, dtype=np.float32)
    
    # Expand alphas for broadcasting
    garment_alpha_3d = np.expand_dims(garment_alpha_blur, axis=2)
    
    # 3. Alpha Blending Equation
    # Result = (Garment * Garment_Alpha) + (Avatar * (1 - Garment_Alpha))
    composite = (garment_rgb * garment_alpha_3d) + (avatar_rgb * (1.0 - garment_alpha_3d))
    
    # 4. Shadow Preservation (Multiply avatar intensity over garment)
    # Convert avatar to grayscale for shadow map
    avatar_gray = cv2.cvtColor(avatar_img, cv2.COLOR_BGRA2GRAY) / 255.0
    shadow_map = np.expand_dims(avatar_gray, axis=2)
    
    # Blend shadow softly (mix by 20% shadow intensity onto garment areas)
    composite = np.where(garment_alpha_3d > 0.1, 
                         composite * (0.8 + 0.2 * shadow_map), 
                         composite)
    
    # Build final RGBA image
    final_rgba = np.zeros((avatar_img.shape[0], avatar_img.shape[1], 4), dtype=np.uint8)
    final_rgba[:, :, :3] = np.clip(composite, 0, 255).astype(np.uint8)
    
    # The final alpha is the max of the avatar and garment alpha
    final_alpha = np.maximum(avatar_alpha, garment_alpha_blur) * 255.0
    final_rgba[:, :, 3] = np.clip(final_alpha, 0, 255).astype(np.uint8)
    
    return final_rgba
