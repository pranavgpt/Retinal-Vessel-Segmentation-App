import io
from pathlib import Path
from typing import Dict, Tuple

import streamlit as st
from PIL import Image

# Lazy imports - only import PyTorch when needed
def get_torch():
    """Lazy import of torch to avoid Streamlit file watcher conflicts"""
    import torch
    return torch

def get_models():
    """Lazy import of model functions"""
    from core.models import build_model, load_checkpoint, find_available_models, peek_out_channels
    return build_model, load_checkpoint, find_available_models, peek_out_channels

def get_inference():
    """Lazy import of inference function"""
    from core.inference import run_inference
    return run_inference


st.set_page_config(page_title="Retinal Vessel Segmentation", page_icon="🩺", layout="wide")

# Resolve directories
app_dir = Path(__file__).parent
project_root = app_dir.parent

def main():
    st.title("🩺 Retinal Vessel Segmentation")
    st.markdown("Upload a retinal image to segment blood vessels using deep learning models.")
    
    # Only import PyTorch when we actually need it
    torch = get_torch()
    build_model, load_checkpoint, find_available_models, peek_out_channels = get_models()
    run_inference = get_inference()
    
    # Rest of your Streamlit app code here...
    # (You can copy the rest from your original streamlit_app.py)
    
    st.info("This version uses lazy imports to avoid PyTorch/Streamlit conflicts")

if __name__ == "__main__":
    main()
