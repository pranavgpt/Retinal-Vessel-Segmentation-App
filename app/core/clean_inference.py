"""
Clean inference pipeline for high-fidelity vessel segmentation.
Specifically designed for DeepLabV3+ to preserve thin, precise vessel predictions.
"""

from typing import Tuple
import torch
from PIL import Image

from .preprocessing import preprocess_image
from .clean_postprocessing import (
    clean_logits_to_mask, 
    clean_probability_to_mask,
    clean_overlay_mask_on_image, 
    numpy_to_pil
)


def run_clean_inference(model: torch.nn.Module,
                       image_pil: Image.Image,
                       device: torch.device,
                       threshold: float = 0.01,
                       img_size: int = 512,
                       normalization: str = "imagenet",
                       vessel_class: int = 0,
                       use_clahe: bool = False,
                       enhance_red: bool = True,
                       return_probability_map: bool = False) -> Tuple[Image.Image, Image.Image]:
    """
    Run clean inference pipeline that preserves thin vessel details.
    
    Args:
        model: The PyTorch model to use for inference
        image_pil: Input image as PIL Image
        device: Device to run inference on (cuda/cpu)
        threshold: Probability threshold for binary mask
        img_size: Size to resize input image to
        normalization: Normalization method
        vessel_class: Class index for multi-class segmentation
        use_clahe: Whether to apply CLAHE preprocessing
        enhance_red: Whether to enhance red channel
        return_probability_map: Whether to return probability map instead of binary mask
        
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
            image_pil, 
            img_size=img_size, 
            use_clahe=use_clahe, 
            enhance_red=enhance_red, 
            normalization=normalization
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
                    logits = model(batch)
            else:
                logits = model(batch)
    except Exception as e:
        raise ValueError(f"Model inference failed: {e}")
    
    # Validate model output
    if logits is None or logits.numel() == 0:
        raise ValueError("Model returned empty logits")
    
    # Convert logits to clean mask
    if return_probability_map:
        # Return grayscale probability map (preserves intensity gradients)
        mask_u8 = clean_probability_to_mask(
            logits, 
            orig_size, 
            threshold=threshold, 
            vessel_class=vessel_class
        )
    else:
        # Return clean binary mask (sharp, thin vessels)
        mask_u8 = clean_logits_to_mask(
            logits, 
            orig_size, 
            threshold=threshold, 
            vessel_class=vessel_class,
            preserve_thin_vessels=True
        )
    
    # Create clean visualization overlay
    overlay_u8 = clean_overlay_mask_on_image(
        image_rgb01, 
        mask_u8, 
        color=(0, 255, 0), 
        alpha=0.5
    )
    
    return numpy_to_pil(mask_u8), numpy_to_pil(overlay_u8)


def run_deeplabv3_inference(model: torch.nn.Module,
                           image_pil: Image.Image,
                           device: torch.device,
                           threshold: float = 0.01,
                           visualization_mode: str = "binary") -> Tuple[Image.Image, Image.Image]:
    """
    Specialized inference function for DeepLabV3+ with optimal settings.
    
    Args:
        model: DeepLabV3+ model
        image_pil: Input fundus image
        device: Device to run inference on
        threshold: Probability threshold (0.01-0.05 recommended for DeepLabV3+)
        visualization_mode: "binary" for sharp vessels, "probability" for intensity gradients
        
    Returns:
        Tuple of (mask as PIL Image, overlay visualization as PIL Image)
    """
    return run_clean_inference(
        model=model,
        image_pil=image_pil,
        device=device,
        threshold=threshold,
        img_size=512,
        normalization="imagenet",  # DeepLabV3+ uses ImageNet normalization
        vessel_class=0,
        use_clahe=False,  # Keep original image quality
        enhance_red=True,  # Enhance red channel for better vessel contrast
        return_probability_map=(visualization_mode == "probability")
    )
