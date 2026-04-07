"""
Ensemble inference pipeline for retinal vessel segmentation.
Handles ensemble models that output probabilities instead of logits.
"""

from typing import Tuple
import torch
from PIL import Image

from .preprocessing import preprocess_image
from .postprocessing import overlay_mask_on_image, numpy_to_pil
import cv2
import numpy as np


def ensemble_logits_to_mask(probs: torch.Tensor,
                           orig_size: Tuple[int, int],
                           threshold: float = 0.5,
                           vessel_class: int = 0,
                           invert: bool = False,
                           intensity_based: bool = True,
                           vessel_thickness: int = 3) -> np.ndarray:
    """
    Convert ensemble probabilities (NOT logits) to mask.
    
    Args:
        probs: Ensemble output probabilities [1,1,H,W] in range [0,1]
        orig_size: Original image size (height, width)
        threshold: Probability threshold for binary segmentation
        vessel_class: Class index (unused for ensemble)
        invert: Whether to invert the mask
        intensity_based: Whether to use intensity-based visualization
        vessel_thickness: Thickness parameter for morphological operations
        
    Returns:
        Mask as numpy array (grayscale or RGB depending on parameters)
    """
    # Input validation
    if probs is None or probs.numel() == 0:
        oh, ow = orig_size
        return np.zeros((int(oh), int(ow)), dtype=np.uint8)
    
    with torch.no_grad():
        # Ensemble already outputs probabilities, no need for sigmoid
        prob_map = probs[0, 0].cpu().numpy()
    
    # Validate probability map
    if prob_map is None or prob_map.size == 0:
        oh, ow = orig_size
        return np.zeros((int(oh), int(ow)), dtype=np.uint8)
    
    # Check for NaN or infinite values
    if np.any(np.isnan(prob_map)) or np.any(np.isinf(prob_map)):
        prob_map = np.nan_to_num(prob_map, nan=0.0, posinf=1.0, neginf=0.0)
    
    # Store original probability map
    prob_map_original = prob_map.copy()
    
    # Threshold to get binary mask
    binary_mask = (prob_map > threshold).astype(np.uint8)
    if invert:
        binary_mask = 1 - binary_mask
    
    # Validate original size
    if len(orig_size) != 2:
        oh, ow = 512, 512
    else:
        oh, ow = orig_size
    
    ow, oh = max(1, int(ow)), max(1, int(oh))
    
    # Resize to original size
    try:
        binary_mask = cv2.resize(binary_mask, (ow, oh), interpolation=cv2.INTER_NEAREST)
        prob_map = cv2.resize(prob_map_original, (ow, oh), interpolation=cv2.INTER_LINEAR)
    except Exception as e:
        print(f"Resize error: {e}")
        return np.zeros((oh, ow), dtype=np.uint8)
    
    # Minimal morphological operations to clean noise
    kernel = np.ones((3, 3), np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    # Always return clean binary mask for ensemble models
    # Intensity-based visualization can cause issues with ensemble probability ranges
    return (binary_mask * 255).astype(np.uint8)


def run_ensemble_inference(model: torch.nn.Module,
                          image_pil: Image.Image,
                          device: torch.device,
                          use_clahe: bool = False,
                          enhance_red: bool = True,
                          threshold: float = 0.5,
                          img_size: int = 512,
                          normalization: str = "zero_center_0.5",
                          vessel_class: int = 0,
                          invert: bool = False,
                          intensity_based: bool = True,
                          vessel_thickness: int = 3,
                          color_coded: bool = False) -> Tuple[Image.Image, Image.Image]:
    """
    Run inference pipeline specifically for ensemble models.
    
    Args:
        model: Ensemble model that outputs probabilities
        image_pil: Input image as PIL Image
        device: Device to run inference on (cuda/cpu)
        use_clahe: Whether to apply CLAHE preprocessing
        enhance_red: Whether to enhance red channel
        threshold: Probability threshold for binary mask
        img_size: Size to resize input image to
        normalization: Normalization method
        vessel_class: Class index (unused for ensemble)
        invert: Whether to invert the output mask
        intensity_based: Whether to use intensity-based visualization
        vessel_thickness: Thickness parameter for morphological operations
        color_coded: Whether to return color-coded vessel visualization
        
    Returns:
        Tuple of (mask as PIL Image, overlay visualization as PIL Image)
    """
    # Input validation
    if model is None:
        raise ValueError("Model is None")
    if image_pil is None:
        raise ValueError("Input image is None")
    
    # Ensure model is in evaluation mode
    model.to(device).eval()
    
    # Preprocess the image
    try:
        batch, orig_size, image_rgb01 = preprocess_image(
            image_pil, img_size=img_size, use_clahe=use_clahe, 
            enhance_red=enhance_red, normalization=normalization
        )
    except Exception as e:
        raise ValueError(f"Failed to preprocess image: {e}")
    
    # Validate preprocessing results
    if batch is None or batch.numel() == 0:
        raise ValueError("Preprocessing returned empty batch")
    if len(orig_size) != 2 or orig_size[0] <= 0 or orig_size[1] <= 0:
        raise ValueError(f"Invalid original size: {orig_size}")
    
    batch = batch.to(device)
    
    # Run inference
    try:
        with torch.no_grad():
            if device.type == 'cuda':
                with torch.cuda.amp.autocast():
                    probs = model(batch)  # Ensemble outputs probabilities directly
            else:
                probs = model(batch)  # Ensemble outputs probabilities directly
    except Exception as e:
        raise ValueError(f"Model inference failed: {e}")
    
    # Validate model output
    if probs is None or probs.numel() == 0:
        raise ValueError("Model returned empty probabilities")
    
    # Convert probabilities to mask (NO sigmoid applied here!)
    mask_u8 = ensemble_logits_to_mask(
        probs, orig_size, threshold=threshold, vessel_class=vessel_class,
        invert=invert, intensity_based=intensity_based,
        vessel_thickness=vessel_thickness
    )
    
    # Create visualization overlay
    overlay_u8 = overlay_mask_on_image(image_rgb01, mask_u8, color=(0, 255, 0), alpha=0.5)
    
    return numpy_to_pil(mask_u8), numpy_to_pil(overlay_u8)
