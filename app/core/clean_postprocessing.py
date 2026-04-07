"""
Clean post-processing for high-fidelity vessel segmentation.
Preserves the original model predictions without thick/blurry artifacts.
"""

from typing import Tuple
import cv2
import numpy as np
import torch
from PIL import Image


def clean_logits_to_mask(logits: torch.Tensor,
                        orig_size: Tuple[int, int],
                        threshold: float = 0.01,
                        vessel_class: int = 0,
                        preserve_thin_vessels: bool = True) -> np.ndarray:
    """
    Convert model logits to clean, high-fidelity vessel mask without thick/blurry artifacts.
    
    Args:
        logits: Model output tensor [1, C, H, W]
        orig_size: Original image size (height, width)
        threshold: Probability threshold for binary segmentation
        vessel_class: Class index for multi-class segmentation
        preserve_thin_vessels: Whether to preserve thin vessel details
        
    Returns:
        Clean binary mask as numpy array (0 or 255)
    """
    # Input validation
    if logits is None or logits.numel() == 0:
        oh, ow = orig_size
        return np.zeros((int(oh), int(ow)), dtype=np.uint8)
    
    with torch.no_grad():
        if logits.shape[1] == 1:
            # Binary segmentation
            probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
        else:
            # Multi-class segmentation
            sm = torch.softmax(logits, dim=1)
            vessel_class = max(0, min(vessel_class, logits.shape[1]-1))
            probs = sm[0, vessel_class].cpu().numpy()
    
    # Validate probability map
    if probs is None or probs.size == 0:
        oh, ow = orig_size
        return np.zeros((int(oh), int(ow)), dtype=np.uint8)
    
    # Handle NaN/inf values
    if np.any(np.isnan(probs)) or np.any(np.isinf(probs)):
        probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
    
    # Apply threshold to get binary mask
    binary_mask = (probs > threshold).astype(np.uint8)
    
    # Validate original size
    if len(orig_size) != 2:
        oh, ow = 512, 512
    else:
        oh, ow = orig_size
    
    ow, oh = max(1, int(ow)), max(1, int(oh))
    
    # Resize to original size using NEAREST interpolation to preserve sharp edges
    try:
        if binary_mask.shape != (oh, ow):
            binary_mask = cv2.resize(binary_mask, (ow, oh), interpolation=cv2.INTER_NEAREST)
    except Exception as e:
        print(f"Resize error: {e}")
        return np.zeros((oh, ow), dtype=np.uint8)
    
    if preserve_thin_vessels:
        # MINIMAL post-processing to preserve thin vessels
        # Only remove single isolated pixels (1x1 noise)
        kernel_tiny = np.ones((1, 1), np.uint8)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel_tiny, iterations=1)
    else:
        # Standard noise removal
        kernel = np.ones((3, 3), np.uint8)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Convert to 0-255 range
    return (binary_mask * 255).astype(np.uint8)


def clean_probability_to_mask(logits: torch.Tensor,
                             orig_size: Tuple[int, int],
                             threshold: float = 0.01,
                             vessel_class: int = 0) -> np.ndarray:
    """
    Convert model logits to grayscale probability map (preserves intensity gradients).
    
    Args:
        logits: Model output tensor [1, C, H, W]
        orig_size: Original image size (height, width)
        threshold: Minimum probability threshold (for noise removal)
        vessel_class: Class index for multi-class segmentation
        
    Returns:
        Grayscale probability map as numpy array (0-255)
    """
    # Input validation
    if logits is None or logits.numel() == 0:
        oh, ow = orig_size
        return np.zeros((int(oh), int(ow)), dtype=np.uint8)
    
    with torch.no_grad():
        if logits.shape[1] == 1:
            # Binary segmentation
            probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
        else:
            # Multi-class segmentation
            sm = torch.softmax(logits, dim=1)
            vessel_class = max(0, min(vessel_class, logits.shape[1]-1))
            probs = sm[0, vessel_class].cpu().numpy()
    
    # Validate probability map
    if probs is None or probs.size == 0:
        oh, ow = orig_size
        return np.zeros((int(oh), int(ow)), dtype=np.uint8)
    
    # Handle NaN/inf values
    if np.any(np.isnan(probs)) or np.any(np.isinf(probs)):
        probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
    
    # Validate original size
    if len(orig_size) != 2:
        oh, ow = 512, 512
    else:
        oh, ow = orig_size
    
    ow, oh = max(1, int(ow)), max(1, int(oh))
    
    # Resize to original size using LINEAR interpolation to preserve gradients
    try:
        if probs.shape != (oh, ow):
            probs = cv2.resize(probs, (ow, oh), interpolation=cv2.INTER_LINEAR)
    except Exception as e:
        print(f"Resize error: {e}")
        return np.zeros((oh, ow), dtype=np.uint8)
    
    # Apply minimum threshold to remove noise
    probs[probs < threshold] = 0.0
    
    # Convert to 0-255 range
    prob_map = (probs * 255).astype(np.uint8)
    
    return prob_map


def clean_overlay_mask_on_image(image_rgb01: np.ndarray, 
                               mask_u8: np.ndarray, 
                               color=(0, 255, 0), 
                               alpha: float = 0.4) -> np.ndarray:
    """
    Create clean overlay without artifacts.
    
    Args:
        image_rgb01: Original image in [0,1] float range
        mask_u8: Binary mask in [0,255] uint8 range
        color: RGB color for overlay (0-255 range)
        alpha: Overlay transparency
        
    Returns:
        Blended image as uint8 array
    """
    h, w, _ = image_rgb01.shape
    
    # Create colored overlay
    overlay = np.zeros((h, w, 3), dtype=np.float32)
    overlay[..., 0] = color[0] / 255.0
    overlay[..., 1] = color[1] / 255.0
    overlay[..., 2] = color[2] / 255.0
    
    # Create mask for blending (binary: 0 or 1)
    mask01 = (mask_u8 > 127).astype(np.float32)[..., None]
    
    # Blend images
    blended = (1 - alpha * mask01) * image_rgb01 + (alpha * mask01) * overlay
    blended = np.clip(blended, 0.0, 1.0)
    
    return (blended * 255).astype(np.uint8)


def numpy_to_pil(img_np: np.ndarray) -> Image.Image:
    """Convert numpy array to PIL Image."""
    if img_np.dtype != np.uint8:
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)
    return Image.fromarray(img_np)
