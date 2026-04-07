from typing import Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from .preprocessing import preprocess_image
from .postprocessing import logits_to_mask, overlay_mask_on_image, numpy_to_pil
from .clean_inference import run_deeplabv3_inference
from .ensemble_inference import run_ensemble_inference


def run_inference(model: torch.nn.Module,
                  image_pil: Image.Image,
                  device: torch.device,
                  use_clahe: bool = False,
                  enhance_red: bool = True,
                  threshold: float = 0.1,
                  img_size: int = 512,
                  normalization: str = "zero_center_0.5",
                  vessel_class: int = 0,
                  invert: bool = False,
                  intensity_based: bool = True,
                  vessel_thickness: int = 3,
                  color_coded: bool = False) -> Tuple[Image.Image, Image.Image]:
    """
    Run the full inference pipeline and return (mask_pil, overlay_pil).

    Args:
        model: The PyTorch model to use for inference
        image_pil: Input image as PIL Image
        device: Device to run inference on (cuda/cpu)
        use_clahe: Whether to apply CLAHE preprocessing
        enhance_red: Whether to enhance red channel
        threshold: Probability threshold for binary mask
        img_size: Size to resize input image to
        normalization: Normalization method (zero_center_0.5 is default for UTNet)
        vessel_class: Class index for multi-class segmentation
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
    
    # Route to specialized inference pipelines
    
    # Ensemble models - use ensemble-specific pipeline (handles probability outputs)
    if hasattr(model, '__class__') and 'Ensemble' in model.__class__.__name__:
        return run_ensemble_inference(
            model=model,
            image_pil=image_pil,
            device=device,
            use_clahe=use_clahe,
            enhance_red=enhance_red,
            threshold=threshold,
            img_size=img_size,
            normalization=normalization,
            vessel_class=vessel_class,
            invert=invert,
            intensity_based=intensity_based,
            vessel_thickness=vessel_thickness,
            color_coded=color_coded
        )
    
    # DeepLabV3+ models - use clean inference pipeline (preserves thin vessels)
    elif (hasattr(model, '__class__') and 'DeepLabV3Plus' in model.__class__.__name__):
        # DeepLabV3+ detected - use clean inference pipeline
        visualization_mode = "probability" if intensity_based else "binary"
        return run_deeplabv3_inference(
            model=model,
            image_pil=image_pil,
            device=device,
            threshold=threshold,
            visualization_mode=visualization_mode
        )
    
    # Ensure model is in evaluation mode
    model.to(device).eval()

    # Preprocess the image with error handling
    try:
        batch, orig_size, image_rgb01 = preprocess_image(
            image_pil, img_size=img_size, use_clahe=use_clahe, enhance_red=enhance_red, normalization=normalization
        )
    except Exception as e:
        print(f"Preprocessing error: {e}")
        raise ValueError(f"Failed to preprocess image: {e}")
    
    # Validate preprocessing results
    if batch is None or batch.numel() == 0:
        raise ValueError("Preprocessing returned empty batch")
    if len(orig_size) != 2 or orig_size[0] <= 0 or orig_size[1] <= 0:
        raise ValueError(f"Invalid original size: {orig_size}")
    
    batch = batch.to(device)

    # Run inference with error handling
    try:
        with torch.no_grad():
            if device.type == 'cuda':
                with torch.cuda.amp.autocast():
                    logits = model(batch)
            else:
                logits = model(batch)
    except Exception as e:
        print(f"Model inference error: {e}")
        raise ValueError(f"Model inference failed: {e}")
    
    # Validate model output
    if logits is None or logits.numel() == 0:
        raise ValueError("Model returned empty logits")

    # Convert logits to mask with optional intensity-based visualization
    mask_u8 = logits_to_mask(logits, orig_size, threshold=threshold, vessel_class=vessel_class,
                           invert=invert, intensity_based=intensity_based,
                           vessel_thickness=vessel_thickness, color_coded=color_coded)

    # Create visualization overlay
    # mask_u8 is grayscale (intensity-based or binary)
    overlay_u8 = overlay_mask_on_image(image_rgb01, mask_u8, color=(0, 255, 0), alpha=0.5)

    return numpy_to_pil(mask_u8), numpy_to_pil(overlay_u8)
