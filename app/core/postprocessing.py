from typing import Tuple

import cv2
import numpy as np
import torch
from PIL import Image


def create_intensity_vessel_mask(binary_mask: np.ndarray, prob_map: np.ndarray) -> np.ndarray:
    """
    Create a grayscale intensity-based vessel visualization where thick vessels are bright white
    and thin vessels are lighter gray.

    Args:
        binary_mask: Binary mask of vessels (0 or 1)
        prob_map: Probability map from the model

    Returns:
        Grayscale image with intensity-coded vessels
    """
    # Apply distance transform to measure vessel thickness
    dist_transform = cv2.distanceTransform(binary_mask.astype(np.uint8), cv2.DIST_L2, 5)

    # Normalize distance transform to [0, 1]
    if dist_transform.max() > 0:
        dist_norm = dist_transform / dist_transform.max()
    else:
        dist_norm = dist_transform

    # Create intensity mask
    h, w = binary_mask.shape
    intensity_mask = np.zeros((h, w), dtype=np.uint8)

    # Get vessel pixels
    vessel_pixels = binary_mask > 0

    # Create intensity gradient based on distance transform
    # Apply power transformation to enhance contrast between thick and thin vessels
    # Higher power = more contrast between thick and thin
    enhanced_dist = np.power(dist_norm, 0.4)  # Adjust this value to control contrast

    # Map to intensity values
    # Thick vessels (high distance) -> bright white (255)
    # Thin vessels (low distance) -> lighter gray (120-255)
    # This creates a gradient effect with brighter overall appearance

    # Scale to range [120, 255] for brighter, more visible vessels
    min_intensity = 120  # Minimum intensity for thinnest vessels (brighter than before)
    max_intensity = 255  # Maximum intensity for thickest vessels

    intensity_values = (enhanced_dist * (max_intensity - min_intensity) + min_intensity).astype(np.uint8)
    intensity_mask[vessel_pixels] = intensity_values[vessel_pixels]

    # No blurring - keep sharp vessel edges for clear visualization

    return intensity_mask


def logits_to_mask(logits: torch.Tensor,
                   orig_size: Tuple[int, int],
                   threshold: float = 0.5,
                   vessel_class: int = 1,
                   invert: bool = False,
                   intensity_based: bool = True,
                   vessel_thickness: int = 3,
                   color_coded: bool = False) -> np.ndarray:
    """
    Convert model output logits [1,C,H,W] to a mask resized back to original size.

    Args:
        logits: Model output tensor
        orig_size: Original image size (height, width)
        threshold: Probability threshold for binary segmentation
        vessel_class: Class index for multi-class segmentation
        invert: Whether to invert the mask
        intensity_based: Whether to use intensity-based visualization
        vessel_thickness: Thickness parameter for morphological operations
        color_coded: Whether to return color-coded vessel visualization

    Returns:
        Mask as numpy array (grayscale or RGB depending on color_coded parameter)
    """
    # Input validation
    if logits is None or logits.numel() == 0:
        print("Warning: Empty logits tensor received")
        oh, ow = orig_size
        return np.zeros((int(oh), int(ow)), dtype=np.uint8)
    
    with torch.no_grad():
        if logits.shape[1] == 1:
            probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
        else:
            sm = torch.softmax(logits, dim=1)
            vessel_class = int(vessel_class)
            vessel_class = max(0, min(vessel_class, logits.shape[1]-1))
            probs = sm[0, vessel_class].cpu().numpy()

    # Validate probability map
    if probs is None or probs.size == 0:
        print("Warning: Empty probability map generated")
        oh, ow = orig_size
        return np.zeros((int(oh), int(ow)), dtype=np.uint8)
    
    # Check for NaN or infinite values
    if np.any(np.isnan(probs)) or np.any(np.isinf(probs)):
        print("Warning: NaN or infinite values in probability map, clipping...")
        probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
    
    # Store original probability map for later use
    prob_map_original = probs.copy()

    # Threshold to get binary mask
    binary_mask = (probs > threshold).astype(np.uint8)
    if invert:
        binary_mask = 1 - binary_mask

    # Validate original size
    if len(orig_size) != 2:
        print(f"Warning: Invalid orig_size format: {orig_size}, using default 512x512")
        oh, ow = 512, 512
    else:
        oh, ow = orig_size

    # Ensure dimensions are valid positive integers
    ow, oh = max(1, int(ow)), max(1, int(oh))
    
    # Validate input arrays before resize
    if binary_mask.size == 0 or binary_mask.shape[0] == 0 or binary_mask.shape[1] == 0:
        print(f"Warning: Invalid binary_mask shape: {binary_mask.shape}")
        return np.zeros((oh, ow), dtype=np.uint8)
    
    if prob_map_original.size == 0 or prob_map_original.shape[0] == 0 or prob_map_original.shape[1] == 0:
        print(f"Warning: Invalid prob_map_original shape: {prob_map_original.shape}")
        return np.zeros((oh, ow), dtype=np.uint8)

    # Perform resize with error handling
    try:
        # cv2.resize expects (width, height) format
        binary_mask = cv2.resize(binary_mask, (ow, oh), interpolation=cv2.INTER_NEAREST)
        prob_map = cv2.resize(prob_map_original, (ow, oh), interpolation=cv2.INTER_LINEAR)
    except cv2.error as e:
        print(f"OpenCV resize error: {e}")
        print(f"binary_mask shape: {binary_mask.shape}, target size: ({ow}, {oh})")
        print(f"prob_map_original shape: {prob_map_original.shape}")
        # Return fallback mask
        return np.zeros((oh, ow), dtype=np.uint8)
    except Exception as e:
        print(f"Unexpected resize error: {e}")
        return np.zeros((oh, ow), dtype=np.uint8)

    # Morphology to clean small speckles
    kernel = np.ones((3, 3), np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    # If intensity-based visualization is requested, return grayscale intensity image
    if color_coded:
        return create_intensity_vessel_mask(binary_mask, prob_map)
    
    if intensity_based:
        # Create an intensity-based vessel visualization where main vessels are brighter
        # and smaller vessels are lighter in shade
        
        # 1. Get the original probability map (before thresholding)
        # This contains the model's confidence which correlates with vessel thickness
        # Note: We'll use the resized prob_map from above for intensity calculation
        
        # 2. Apply initial threshold to get binary mask of all vessels
        # Use the original threshold, don't re-threshold
        # binary_mask is already thresholded above
        
        # 3. Clean up the mask with morphological operations (minimal to preserve vessels)
        # Only remove single isolated pixels
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, np.ones((1, 1), np.uint8))
        
        # 5. We'll skip the skeleton step since we don't have ximgproc available
        # Instead, we'll rely on the distance transform and probability map
        
        # 5. Apply distance transform to get distance from vessel center
        dist_transform = cv2.distanceTransform(binary_mask, cv2.DIST_L2, 5)
        
        # 6. Create a mask where intensity varies with vessel thickness
        # Combine the probability map with distance transform
        # Higher probability (main vessels) will be brighter
        # Lower probability (smaller branches) will be lighter
        intensity_mask = np.zeros_like(binary_mask, dtype=np.float32)
        vessel_pixels = binary_mask > 0
        
        # 7. Create a sharper vessel visualization
        # First, create a binary mask with pure white vessels
        sharp_mask = np.zeros_like(binary_mask, dtype=np.uint8)
        sharp_mask[vessel_pixels] = 255
        
        # 8. Apply dilation based on vessel_thickness parameter to control overall vessel width
        # Use different kernel shapes for different vessel thicknesses
        if vessel_thickness == 1:
            kernel = np.ones((1, 1), np.uint8)
            iterations = 1
        elif vessel_thickness == 2:
            kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)  # Cross shape
            iterations = 1
        elif vessel_thickness == 3:
            kernel = np.ones((3, 3), np.uint8)  # Square
            iterations = 1
        elif vessel_thickness == 4:
            kernel = np.ones((3, 3), np.uint8)
            iterations = 2
        else:  # vessel_thickness == 5
            kernel = np.ones((5, 5), np.uint8)
            iterations = 1
        
        # Apply dilation to make vessels thicker
        sharp_mask = cv2.dilate(sharp_mask, kernel, iterations=iterations)
        
        # 9. Use the probability map to create intensity variations
        # IMPORTANT: Ensure prob_map has the same shape as binary_mask after resize
        if prob_map.shape != binary_mask.shape:
            print(f"Warning: Shape mismatch - prob_map: {prob_map.shape}, binary_mask: {binary_mask.shape}")
            # Use binary_mask for intensity calculation instead
            enhanced_prob = np.power(binary_mask.astype(np.float32), 0.3)
        else:
            enhanced_prob = np.power(prob_map, 0.3)  # Lower power value for stronger contrast
        
        # Create the intensity mask
        intensity_mask = np.zeros_like(binary_mask, dtype=np.uint8)
        
        # Only apply intensity to vessel pixels in the dilated mask
        vessel_pixels_dilated = sharp_mask > 0
        
        # Ensure enhanced_prob and vessel_pixels_dilated have compatible shapes
        if enhanced_prob.shape == vessel_pixels_dilated.shape:
            intensity_mask[vessel_pixels_dilated] = (enhanced_prob[vessel_pixels_dilated] * 255).astype(np.uint8)
        else:
            # Fallback: use binary approach
            intensity_mask[vessel_pixels_dilated] = 255
        
        # 10. Apply threshold to make the mask sharper
        # Use a lower threshold to preserve small vessels
        threshold_value = max(1, int(intensity_mask.max() * 0.1))  # 10% of max intensity, minimum 1
        _, intensity_mask = cv2.threshold(intensity_mask, threshold_value, 255, cv2.THRESH_BINARY)
        
        # 11. Clean up small artifacts (use smaller kernel to preserve thin vessels)
        # Remove only very small isolated pixels
        intensity_mask = cv2.morphologyEx(intensity_mask, cv2.MORPH_OPEN, np.ones((1, 1), np.uint8))
        
        # Connect nearby vessel segments
        intensity_mask = cv2.morphologyEx(intensity_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        
        return intensity_mask
    
    else:
        # Return standard binary mask
        return (binary_mask * 255).astype(np.uint8)


def overlay_mask_on_image(image_rgb01: np.ndarray, mask_u8: np.ndarray, color=(0, 255, 0), alpha: float = 0.4) -> np.ndarray:
    """
    Blend a colored mask overlay on an RGB image in [0,1] float.
    """
    h, w, _ = image_rgb01.shape
    overlay = np.zeros((h, w, 3), dtype=np.float32)
    overlay[..., 0] = color[0] / 255.0
    overlay[..., 1] = color[1] / 255.0
    overlay[..., 2] = color[2] / 255.0

    mask01 = (mask_u8 > 127).astype(np.float32)[..., None]
    blended = (1 - alpha * mask01) * image_rgb01 + (alpha * mask01) * overlay
    blended = np.clip(blended, 0.0, 1.0)
    return (blended * 255).astype(np.uint8)


def numpy_to_pil(img_np: np.ndarray) -> Image.Image:
    if img_np.dtype != np.uint8:
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)
    return Image.fromarray(img_np)
