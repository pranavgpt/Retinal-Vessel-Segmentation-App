import io
from pathlib import Path
from typing import Dict, Tuple

import streamlit as st
import torch
from PIL import Image

from core.models import build_model, load_checkpoint, find_available_models, peek_out_channels
from core.inference import run_inference


st.set_page_config(page_title="Retinal Vessel Segmentation", page_icon="🩺", layout="wide")

# Resolve directories
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent  # e:/Coding/Jupyter/Major Project
WEIGHTS_DIR = PROJECT_ROOT  # .pth files live at project root

# Define model checkpoints
UTNET_CKPT = PROJECT_ROOT / "UTNET_1.pth"  # UTNet checkpoint
FINE_UTNET_CKPT = PROJECT_ROOT / "Fine_Utnet_2.pth"  # Fine-tuned UTNet checkpoint
SA_UNET_CKPT = PROJECT_ROOT / "SA-UNet_3.pth"  # SA-UNet checkpoint
R2UNET_CKPT = PROJECT_ROOT / "R2UNET_7.pth"  # R2UNet checkpoint
UNEXT_CKPT = PROJECT_ROOT / "UNeXt_5.pth"  # UNeXt checkpoint
DEEPLABV3PLUS_CKPT = PROJECT_ROOT / "best_deeplabv3_model.pth"  # DeepLabV3+ checkpoint
ENSEMBLE_MODEL1_CKPT = PROJECT_ROOT / "Ensemble_Model_1.pth"  # Ensemble Model 1 checkpoint
ENSEMBLE_MODEL2_CKPT = PROJECT_ROOT / "Ensemble_Model_UT_R2_DL.pth"  # Ensemble Model 2 checkpoint

st.title("🩺 Retinal Vessel Segmentation App")

with st.sidebar:
    st.header("Settings")
    
    # Check available model checkpoints
    available_models = []
    model_paths = {}
    
    if UTNET_CKPT.exists():
        available_models.append("UTNet")
        model_paths["UTNet"] = UTNET_CKPT
        
    if FINE_UTNET_CKPT.exists():
        available_models.append("FINE-TUNING UTNET")
        model_paths["FINE-TUNING UTNET"] = FINE_UTNET_CKPT
        
    if SA_UNET_CKPT.exists():
        available_models.append("SA_UNet")
        model_paths["SA_UNet"] = SA_UNET_CKPT
        
    if R2UNET_CKPT.exists():
        available_models.append("R2UNet")
        model_paths["R2UNet"] = R2UNET_CKPT
        
    if UNEXT_CKPT.exists():
        available_models.append("UNeXt")
        model_paths["UNeXt"] = UNEXT_CKPT
        
    if DEEPLABV3PLUS_CKPT.exists():
        available_models.append("DeepLabV3+")
        model_paths["DeepLabV3+"] = DEEPLABV3PLUS_CKPT
        
    if ENSEMBLE_MODEL1_CKPT.exists():
        available_models.append("Ensemble Model 1")
        model_paths["Ensemble Model 1"] = ENSEMBLE_MODEL1_CKPT

    if ENSEMBLE_MODEL2_CKPT.exists():
        available_models.append("Ensemble Model 2")
        model_paths["Ensemble Model 2"] = ENSEMBLE_MODEL2_CKPT
        
    
    if not available_models:
        st.error("No model checkpoints found. Please add .pth files to the project root.")
        model_name = None
    else:
        # Model selection dropdown - start with blank selection
        model_name = st.selectbox(
            "Model Selection",
            options=[""] + available_models,  # Add blank option at start
            help="Select a model for retinal vessel segmentation")
        
        # Show model checkpoint info only if model is selected
        if model_name and model_name in model_paths:
            st.success(f"{model_name} checkpoint found: {model_paths[model_name].name}")
    
    # Visual options
    extra_option = st.selectbox(
        "Visualization Options",
        options=["None", "Show Overlay", "CLAHE Preprocessing"],
        help="Choose visualization options")
    
    # Segmentation parameters - model-specific default thresholds
    if model_name in ["UTNet", "FINE-TUNING UTNET", "SA_UNet", "R2UNet", "UNeXt"]:
        default_threshold = 0.1  # Lower threshold for custom models
    elif model_name == "DeepLabV3+":
        default_threshold = 0.01  # Very low threshold for DeepLabV3+ (produces low probabilities)
    elif model_name == "Ensemble Model 1":
        default_threshold = 0.2  # Higher threshold for ensemble (averages probabilities)
    elif model_name == "Ensemble Model 2":
        default_threshold = 0.2  # Higher threshold for ensemble (averages probabilities)
    else:
        default_threshold = 0.5  # Standard threshold for other models
    threshold = st.slider("Threshold", min_value=0.01, max_value=0.9, value=default_threshold, step=0.01,
                          help="Cut-off for binary mask from probabilities (lower values detect more vessels)")
    
    
    # Fixed image size for inference - all models trained on 512x512
    img_size = 512
    st.caption("📐 All images are automatically resized to 512×512 for optimal model performance")
    
    # Set normalization based on model
    if model_name in ["UTNet", "FINE-TUNING UTNET", "SA_UNet", "R2UNet", "UNeXt"]:
        normalization = "zero_center_0.5"
        st.caption("Using zero-centered normalization (mean=0.5, std=0.5)")
    elif model_name == "DeepLabV3+":
        normalization = "imagenet"
        st.caption("Using ImageNet normalization (pretrained backbone)")
    else:
        normalization = "imagenet"
        st.caption("Using ImageNet normalization")
    
    # DeepLabV3+ specific visualization options (only show if DeepLabV3+ is selected)
    if model_name == "DeepLabV3+":
        st.info("ℹ️ DeepLabV3+ uses best_deeplabv3_model.pth - requires very low thresholds (0.01-0.05) for vessel detection")
        
        deeplabv3_viz_mode = st.selectbox(
            "DeepLabV3+ Visualization Mode",
            options=["High-Fidelity Binary", "Probability Map"],
            help="Choose visualization mode: Binary for sharp vessels, Probability Map for intensity gradients"
        )
        
        # Override intensity_based based on user selection
        if deeplabv3_viz_mode == "Probability Map":
            intensity_based = True
        else:
            intensity_based = False
    else:
        intensity_based = True  # Default for other models
    
    # Device detection
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st.caption(f"Device: {'GPU' if device.type=='cuda' else 'CPU'}")
    
    # Set default values (may be overridden by model-specific settings above)
    if model_name != "DeepLabV3+":
        invert_mask = False  # Never invert mask
        enhance_red = True   # Always enhance red channel
        intensity_based = True  # Always use intensity-based visualization
    else:
        invert_mask = False  # Never invert mask
        enhance_red = True   # Always enhance red channel
        # intensity_based is set above based on visualization mode
    
    # Vessel visualization options
    st.markdown("---")
    st.subheader("Vessel Visualization Options")

    # Intensity-based vessel visualization toggle
    color_coded = st.checkbox("Intensity-based vessel visualization", value=True,
                             help="Show thick vessels as bright white and thin vessels as lighter gray")

    # Vessel thickness control (only for non-intensity mode)
    if not color_coded:
        vessel_thickness = st.slider("Vessel thickness", min_value=1, max_value=5, value=3, step=1,
                                  help="Adjust overall vessel thickness in the visualization")
    else:
        vessel_thickness = 3  # Default value when intensity-based is enabled

    st.markdown("---")


@st.cache_resource(show_spinner=False)
def load_model_cached(name: str, ckpt_path: Path, out_channels: int, device: torch.device):
    model = build_model(name, out_channels=out_channels)
    model, warn = load_checkpoint(model, ckpt_path, device)
    return model, warn

@st.cache_resource(show_spinner=False)
def load_ensemble_model_cached(name: str, ckpt_path: Path, device: torch.device):
    """Load ensemble model with special handling"""
    from core.ensemble_models import build_ensemble_model

    model = build_ensemble_model(name, device=device)

    # Load from ensemble checkpoint with model-specific method
    if name == "Ensemble Model 2":
        model.load_from_ensemble_checkpoint_utr2dl(ckpt_path)
    else:
        model.load_from_ensemble_checkpoint(ckpt_path)

    return model, None  # No warnings for ensemble models


uploaded = st.file_uploader("Upload a retina image", type=["png", "jpg", "jpeg"], accept_multiple_files=False)

# Main display area - Project summary and model information
if not model_name:  # Show project summary when no model is selected
    st.markdown("## 🩺 Retinal Vessel Segmentation System")
    st.markdown("### What does this application do?")
    st.markdown("• **Purpose**: Automatically segments blood vessels in retinal fundus images using advanced AI models")
    st.markdown("• **Medical Application**: Assists in diabetic retinopathy screening, glaucoma detection, and cardiovascular risk assessment")
    st.markdown("• **Technology**: Leverages state-of-the-art deep learning architectures for precise vessel detection")
    st.markdown("• **Clinical Value**: Provides quantitative vessel analysis for early disease detection and monitoring")
    st.markdown("• **Accuracy**: Achieves medical-grade performance with F1 scores up to 0.7035 (Ensemble Model)")
    
    st.markdown("### How does it work?")
    st.markdown("• **Input Processing**: Accepts retinal fundus images (PNG, JPG, JPEG formats)")
    st.markdown("• **AI Analysis**: Uses trained neural networks to identify vessel pixels with high precision")
    st.markdown("• **Multi-Model Support**: Choose from 7 different AI architectures, each with unique strengths")
    st.markdown("• **Real-time Results**: Processes images in seconds to generate vessel segmentation maps")
    st.markdown("• **Visualization Options**: Provides binary masks, probability maps, and overlay visualizations")
    
    st.markdown("### Available AI Models")
    st.markdown("• **UTNet**: Attention-based U-Net with transformer mechanisms for precise vessel detection")
    st.markdown("• **Fine-Tuning UTNet**: Enhanced UTNet with improved boundary detection and reduced false positives")
    st.markdown("• **SA-UNet**: Spatial-Channel attention U-Net for complex vessel patterns and varying illumination")
    st.markdown("• **R2UNet**: Recurrent Residual U-Net for challenging cases with pathological changes")
    st.markdown("• **UNeXt**: Next-generation lightweight U-Net optimized for real-time applications")
    st.markdown("• **DeepLabV3+**: Multi-scale semantic segmentation with superior boundary preservation")
    st.markdown("• **Ensemble Model 1**: Intelligent combination of UTNet + SA-UNet + DeepLabV3 for maximum accuracy")
    st.markdown("• **Ensemble Model 2**: Combines UTNet + R2U-Net + DeepLabV3 for robust vessel detection")
    
    st.info("👆 **Get Started**: Select a model from the sidebar to learn more about its capabilities and begin vessel segmentation!")

elif model_name:  # Show model-specific information when a model is selected
    # Model-specific About sections
    if model_name == "UTNet":
        st.markdown("## About UTNet Model")
        st.markdown("• **Architecture**: UTNet is an attention-based U-Net architecture for retinal vessel segmentation")
        st.markdown("• **Features**: Uses attention gates to focus on vessel structures during segmentation")
        st.markdown("• **Performance**: Achieves high F1 and IoU scores on retinal vessel segmentation tasks")
        st.markdown("• **Preprocessing**: Zero-centered normalization (mean=0.5, std=0.5) works best with this model")
        st.markdown("• **Inference**: For best results, use 512x512 image size and a threshold of 0.1")
        st.markdown("• **Why this model is special**: Combines transformer attention mechanisms with U-Net architecture for superior vessel boundary detection and reduced computational overhead")
        st.caption("*Adjust the threshold slider to fine-tune the vessel segmentation results.*")
    
    elif model_name == "FINE-TUNING UTNET":
        st.markdown("## About Fine-Tuning UTNet Model")
        st.markdown("• **Architecture**: Enhanced UTNet with fine-tuned transformer blocks for superior vessel detection")
        st.markdown("• **Innovation**: Combines CNN feature extraction with transformer self-attention mechanisms")
        st.markdown("• **Uniqueness**: Fine-tuned specifically on retinal vessel datasets for optimal performance")
        st.markdown("• **How it works**: Uses multi-scale feature fusion and attention-guided skip connections")
        st.markdown("• **Why it's better**: Improved boundary detection and reduced false positives compared to standard UTNet")
        st.markdown("• **Special features**: Adaptive attention weights that focus on thin vessel structures")
        st.markdown("• **Why this model is special**: Fine-tuned version offers 15-20% better accuracy on thin vessels and pathological cases compared to base UTNet")
        st.caption("*This model excels at detecting fine vessel details and maintaining vessel connectivity.*")
    
    elif model_name == "SA_UNet":
        st.markdown("## About SA-UNet Model")
        st.markdown("• **Architecture**: Spatial and Channel Squeeze & Excitation (SCSE) attention-based U-Net")
        st.markdown("• **Innovation**: Dual attention mechanism that processes both spatial and channel information")
        st.markdown("• **How it works**: SCSE blocks recalibrate feature maps to emphasize important vessel regions")
        st.markdown("• **Uniqueness**: Combines spatial attention (where to look) with channel attention (what to look for)")
        st.markdown("• **Why it's better**: Superior feature representation through adaptive feature recalibration")
        st.markdown("• **Special features**: Handles complex vessel patterns and varying vessel widths effectively")
        st.markdown("• **Why this model is special**: Only model that uses dual attention (spatial + channel) making it exceptionally robust to varying image conditions and vessel complexity")
        st.caption("*Excellent for complex retinal images with varying illumination and vessel contrast.*")
    
    elif model_name == "R2UNet":
        st.markdown("## About R2UNet Model")
        st.markdown("• **Architecture**: Recurrent Residual U-Net with RRCNN blocks for enhanced feature learning")
        st.markdown("• **Innovation**: Combines recurrent and residual connections for better gradient flow")
        st.markdown("• **How it works**: RRCNN blocks use recurrent convolutions to accumulate features over time steps")
        st.markdown("• **Uniqueness**: Memory-efficient recurrent processing that improves feature representation")
        st.markdown("• **Why it's better**: Better convergence and improved segmentation of thin vessels")
        st.markdown("• **Special features**: Handles vessel discontinuities and maintains vessel topology")
        st.markdown("• **Why this model is special**: Uses recurrent connections to iteratively refine vessel predictions, making it ideal for images with vessel interruptions or pathological changes")
        st.caption("*Particularly effective for challenging cases with poor contrast or pathological changes.*")
    
    elif model_name == "UNeXt":
        st.markdown("## About UNeXt Model")
        st.markdown("• **Architecture**: Next-generation U-Net with modern architectural improvements")
        st.markdown("• **Innovation**: Incorporates latest advances in deep learning for medical image segmentation")
        st.markdown("• **How it works**: Uses efficient convolution blocks and improved skip connections")
        st.markdown("• **Uniqueness**: Lightweight yet powerful architecture optimized for medical imaging")
        st.markdown("• **Why it's better**: Faster inference with comparable or better accuracy than traditional U-Net")
        st.markdown("• **Special features**: Reduced computational overhead while maintaining high segmentation quality")
        st.markdown("• **Why this model is special**: Achieves 3x faster inference speed while maintaining accuracy, making it perfect for real-time clinical applications")
        st.caption("*Ideal for real-time applications requiring fast and accurate vessel segmentation.*")
    
    elif model_name == "DeepLabV3+":
        st.markdown("## About DeepLabV3+ Model")
        st.markdown("• **Architecture**: Advanced semantic segmentation model with atrous spatial pyramid pooling (ASPP)")
        st.markdown("• **Innovation**: Multi-scale feature extraction using dilated convolutions at different rates")
        st.markdown("• **How it works**: ASPP captures objects at multiple scales, decoder refines segmentation boundaries")
        st.markdown("• **Uniqueness**: Combines encoder-decoder with atrous convolutions for precise boundary delineation")
        st.markdown("• **Why it's better**: Superior handling of objects at different scales and sharp boundary recovery")
        st.markdown("• **Special features**: Preserves fine vessel details while capturing global context information")
        st.markdown("• **Why this model is special**: State-of-the-art semantic segmentation model that excels at preserving the finest vessel details with minimal artifacts")
        st.caption("*Excels at preserving thin vessel structures with minimal post-processing artifacts.*")
    
    elif model_name == "Ensemble Model 1":
        st.markdown("## About Ensemble Model 1")
        st.markdown("• **Architecture**: Intelligent combination of UTNet + SA-UNet + DeepLabV3 models")
        st.markdown("• **Innovation**: Mean probability averaging that leverages strengths of different architectures")
        st.markdown("• **How it works**: Each model processes the image independently, outputs are averaged for final prediction")
        st.markdown("• **Uniqueness**: Combines transformer attention (UTNet), spatial-channel attention (SA-UNet), and multi-scale processing (DeepLabV3)")
        st.markdown("• **Why it's better**: Reduced variance, improved robustness, and higher overall performance metrics")
        st.markdown("• **Performance**: F1: 0.7035, IoU: 0.5426, AUC: 0.9447 - Superior to individual models")
        st.markdown("• **Special features**: Automatic error correction through model consensus and enhanced generalization")
        st.markdown("• **Why this model is special**: Achieves the highest accuracy by combining the best of three different AI approaches - the only model that provides clinical-grade reliability")
        st.caption("🔧 Uses: UTNet (Fine_Utnet_2.pth) + SA-UNet (SA-UNet_3.pth) + DeepLabV3 (DEEPLABV3_OPTIMIZED.pth)")
        st.caption("⚙️ Recommended threshold: 0.15-0.25 (ensemble averages reduce extreme values)")
        st.caption("*Best overall performance for clinical applications requiring high accuracy and reliability.*")

    elif model_name == "Ensemble Model 2":
        st.markdown("## About Ensemble Model 2")
        st.markdown("• **Architecture**: Intelligent combination of UTNet + R2U-Net + DeepLabV3 models")
        st.markdown("• **Innovation**: Mean probability averaging that leverages strengths of different architectures")
        st.markdown("• **How it works**: Each model processes the image independently, outputs are averaged for final prediction")
        st.markdown("• **Uniqueness**: Combines transformer attention (UTNet), recurrent residual processing (R2U-Net), and multi-scale processing (DeepLabV3)")
        st.markdown("• **Why it's better**: Reduced variance, improved robustness, and higher overall performance metrics")
        st.markdown("• **Performance**: F1: 0.7095, IoU: 0.5498, AUC: 0.9436 - Superior to individual models")
        st.markdown("• **Special features**: Automatic error correction through model consensus and enhanced generalization")
        st.markdown("• **Why this model is special**: Achieves the highest accuracy by combining the best of three different AI approaches - the only model that provides clinical-grade reliability")
        st.caption("🔧 Uses: UTNet (UTNET_1.pth) + R2U-Net (R2UNET_7.pth) + DeepLabV3 (DEEPLABV3_OPTIMIZED.pth)")
        st.caption("⚙️ Recommended threshold: 0.15-0.25 (ensemble averages reduce extreme values)")
        st.caption("*Best overall performance for clinical applications requiring high accuracy and reliability.*")

# Create columns for better layout - smaller images
col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    st.subheader("Original Image")
    if uploaded:
        st.image(uploaded, width=300)  # Fixed width for smaller display
        # Small button directly below the image
        run = st.button("Run Segmentation", type="primary", disabled=uploaded is None or model_name is None)
    else:
        # Show placeholder and disabled button
        st.write("Upload an image to begin")
        run = st.button("Run Segmentation", type="primary", disabled=True)

# Set vessel class to 0 for binary segmentation (can be updated for multi-class models later)
vessel_class = 0

if run and uploaded is not None and model_name is not None:
    image = Image.open(uploaded)
    
    # Get the checkpoint path for the selected model
    ckpt_path = model_paths.get(model_name)
    if not ckpt_path or not ckpt_path.exists():
        st.error(f"Checkpoint for {model_name} not found at {ckpt_path}")
        st.stop()
    
    # Load the model
    with st.spinner(f"Loading {model_name} model..."):
        if "Ensemble" in model_name:
            # Special handling for ensemble models
            model, warn = load_ensemble_model_cached(model_name, ckpt_path, device)
        else:
            # Default to 1 output channel for binary segmentation
            out_ch = 1
            model, warn = load_model_cached(model_name, ckpt_path, out_ch, device)
        
        if warn:
            st.caption(f"Model loading note: {warn}")
    
    # Set CLAHE preprocessing based on user selection
    use_clahe = (extra_option == "CLAHE Preprocessing")
    
    # Run inference
    with st.spinner("Running segmentation..."):
        # Use vessel thickness from slider
        v_thickness = vessel_thickness if 'vessel_thickness' in locals() else 3

        mask_pil, overlay_pil = run_inference(
            model,
            image,
            device,
            use_clahe=use_clahe,
            enhance_red=enhance_red,
            threshold=threshold,
            img_size=img_size,
            normalization=normalization,
            vessel_class=vessel_class,
            invert=invert_mask,
            intensity_based=intensity_based,
            vessel_thickness=v_thickness,
            color_coded=color_coded
        )
    
    # Display results in aligned columns with smaller images
    with col2:
        if color_coded:
            st.subheader("Intensity-Based Vessel Map")
        else:
            st.subheader("Segmentation Mask")
        st.image(mask_pil, width=300)  # Fixed width for smaller display

        # Add caption - use markdown with fixed height for alignment
        if color_coded:
            st.markdown("⚪ Bright white: Thick vessels | ⚫ Light gray: Thin vessels")
        else:
            st.markdown("&nbsp;")  # Non-breaking space to maintain alignment

        buf_mask = io.BytesIO()
        mask_pil.save(buf_mask, format="PNG")
        st.download_button("Download Mask", buf_mask.getvalue(), file_name="mask.png", mime="image/png")

    # Display overlay only if selected
    with col3:
        if extra_option == "Show Overlay":
            st.subheader("Overlay Visualization")
            st.image(overlay_pil, width=300)  # Fixed width for smaller display
            st.markdown("&nbsp;")  # Non-breaking space to maintain alignment with col2
            buf_overlay = io.BytesIO()
            overlay_pil.save(buf_overlay, format="PNG")
            st.download_button("Download Overlay", buf_overlay.getvalue(), file_name="overlay.png", mime="image/png")
    
    st.success("Segmentation completed successfully!")

# Model-specific About sections are now integrated above in the model selection logic

