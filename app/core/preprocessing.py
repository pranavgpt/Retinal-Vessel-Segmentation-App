from typing import Tuple
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def apply_clahe_to_rgb(img_rgb: np.ndarray, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """
    Apply CLAHE to the L-channel in LAB color space, return enhanced RGB image (uint8 or float in [0,255]).
    img_rgb should be HxWx3, dtype uint8.
    """
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    return enhanced


def enhance_red_channel(img_rgb: np.ndarray, enhancement_factor: float = 1.2) -> np.ndarray:
    """
    Enhance the red channel of an RGB image to make it more reddish like the training data.
    """
    # Convert to float for processing
    img_float = img_rgb.astype(np.float32) / 255.0
    
    # Split into channels
    r, g, b = cv2.split(img_float)
    
    # Enhance red channel
    r = np.clip(r * enhancement_factor, 0, 1)
    
    # Reduce other channels slightly
    g = np.clip(g * 0.9, 0, 1)
    b = np.clip(b * 0.9, 0, 1)
    
    # Merge channels back
    enhanced = cv2.merge((r, g, b))
    
    # Convert back to uint8
    return (enhanced * 255).astype(np.uint8)


def preprocess_image(image_pil: Image.Image,
                     img_size: int = 512,
                     use_clahe: bool = False,
                     enhance_red: bool = False,
                     normalization: str = "imagenet",
                     ) -> Tuple[torch.Tensor, Tuple[int, int], np.ndarray]:
    """
    Convert PIL image to tensor normalized to [0,1] then mean/std normalization matching training.
    Returns:
      - batched tensor [1,3,H,W]
      - original size (H,W)
      - original RGB image as numpy (H,W,3) float in [0,1]
    """
    # Input validation
    if image_pil is None:
        raise ValueError("Input image is None")
    
    image_pil = image_pil.convert("RGB")
    orig_w, orig_h = image_pil.size
    
    # Validate image dimensions
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"Invalid image dimensions: {orig_w}x{orig_h}")
    
    img_np = np.array(image_pil)  # uint8 HxWx3
    
    # Validate numpy array
    if img_np.size == 0 or len(img_np.shape) != 3:
        raise ValueError(f"Invalid image array shape: {img_np.shape}")
    
    # Store original for display
    img_orig = img_np.copy()
    
    # Apply CLAHE if requested
    if use_clahe:
        img_np = apply_clahe_to_rgb(img_np)
        
    # Enhance red channel if requested (to match training data)
    if enhance_red:
        img_np = enhance_red_channel(img_np)

    # resize to square
    img_resized = cv2.resize(img_np, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

    # to float [0,1]
    img_resized = img_resized.astype(np.float32) / 255.0

    # normalize similar to training
    if normalization.lower().startswith("imagenet"):
        # Recommended when encoder was pretrained on ImageNet (e.g., torchvision/smp encoders)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    else:
        # Common simple normalization used in some notebooks
        mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    img_norm = (img_resized - mean) / std

    # to tensor [1,3,H,W]
    tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).contiguous()

    # original image as float [0,1] - use the original image for display
    img_float01 = img_orig.astype(np.float32) / 255.0
    return tensor, (orig_h, orig_w), img_float01
