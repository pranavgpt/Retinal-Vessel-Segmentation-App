#!/usr/bin/env python3
"""
Test script for the new Ensemble Model 2 (UT_R2_DL)
This script tests the complete functionality of the new ensemble model.
"""

import sys
import os
from pathlib import Path
import torch
import numpy as np
from PIL import Image

# Add app directory to path
sys.path.append('app')

def test_ensemble_model():
    """Test the Ensemble Model 2 functionality"""
    print("🧪 Testing Ensemble Model 2")
    print("=" * 50)
    
    # Test 1: Model creation
    print("\n1. Testing model creation...")
    try:
        from core.ensemble_models import build_ensemble_model
        device = torch.device('cpu')  # Use CPU for testing
        model = build_ensemble_model('Ensemble Model 2', device=device)
        print("✅ Model creation successful")
        print(f"   Model type: {type(model)}")
        print(f"   Device: {model.device}")
    except Exception as e:
        print(f"❌ Model creation failed: {e}")
        return False
    
    # Test 2: Checkpoint loading
    print("\n2. Testing checkpoint loading...")
    checkpoint_path = Path('Ensemble_Model_UT_R2_DL.pth')
    if not checkpoint_path.exists():
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return False
    
    try:
        model.load_from_ensemble_checkpoint_utr2dl(checkpoint_path)
        print("✅ Checkpoint loading successful")
    except Exception as e:
        print(f"❌ Checkpoint loading failed: {e}")
        return False
    
    # Test 3: Forward pass
    print("\n3. Testing forward pass...")
    try:
        dummy_input = torch.randn(1, 3, 512, 512)
        with torch.no_grad():
            output = model(dummy_input)
        print(f"✅ Forward pass successful")
        print(f"   Input shape: {dummy_input.shape}")
        print(f"   Output shape: {output.shape}")
        print(f"   Output range: [{output.min().item():.4f}, {output.max().item():.4f}]")
    except Exception as e:
        print(f"❌ Forward pass failed: {e}")
        return False
    
    # Test 4: Streamlit integration
    print("\n4. Testing Streamlit integration...")
    try:
        from streamlit_app import load_ensemble_model_cached
        cached_model, warn = load_ensemble_model_cached('Ensemble Model 2', checkpoint_path, device)
        print("✅ Streamlit integration successful")
        if warn:
            print(f"   Warning: {warn}")
    except Exception as e:
        print(f"❌ Streamlit integration failed: {e}")
        return False
    
    # Test 5: Inference pipeline
    print("\n5. Testing inference pipeline...")
    try:
        from core.inference import run_inference
        
        # Create a dummy RGB image
        dummy_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        dummy_pil = Image.fromarray(dummy_image)
        
        # Run inference
        mask_pil, overlay_pil = run_inference(
            model=model,
            image_pil=dummy_pil,
            device=device,
            use_clahe=False,
            enhance_red=True,
            threshold=0.2,
            img_size=512,
            normalization="zero_center_0.5",
            vessel_class=0,
            invert=False,
            intensity_based=True,
            vessel_thickness=3,
            color_coded=False
        )
        
        print("✅ Inference pipeline successful")
        print(f"   Mask size: {mask_pil.size}")
        print(f"   Overlay size: {overlay_pil.size}")
        
    except Exception as e:
        print(f"❌ Inference pipeline failed: {e}")
        return False
    
    print("\n" + "=" * 50)
    print("🎉 All tests passed! Ensemble Model UT_R2_DL is working correctly.")
    return True

def test_model_availability():
    """Test if the model appears in the Streamlit app"""
    print("\n🔍 Testing model availability in Streamlit app...")
    
    # Check if checkpoint exists
    checkpoint_path = Path('Ensemble_Model_UT_R2_DL.pth')
    print(f"Checkpoint exists: {checkpoint_path.exists()}")
    
    if checkpoint_path.exists():
        print(f"Checkpoint size: {checkpoint_path.stat().st_size / (1024*1024):.1f} MB")
    
    # Test model detection logic from streamlit_app.py
    PROJECT_ROOT = Path('.')
    ENSEMBLE_MODEL_UTR2DL_CKPT = PROJECT_ROOT / "Ensemble_Model_UT_R2_DL.pth"
    
    available_models = []
    model_paths = {}
    
    if ENSEMBLE_MODEL_UTR2DL_CKPT.exists():
        available_models.append("Ensemble Model 2")
        model_paths["Ensemble Model 2"] = ENSEMBLE_MODEL_UTR2DL_CKPT
        print("✅ Model will be available in Streamlit app")
        print(f"   Model name: Ensemble Model 2")
        print(f"   Checkpoint path: {ENSEMBLE_MODEL_UTR2DL_CKPT}")
    else:
        print("❌ Model will NOT be available in Streamlit app")
    
    return len(available_models) > 0

if __name__ == "__main__":
    print("🚀 Starting Ensemble Model 2 Test Suite")
    
    # Test model availability
    if not test_model_availability():
        print("❌ Model not available, exiting...")
        sys.exit(1)
    
    # Test full functionality
    if test_ensemble_model():
        print("\n✅ All tests completed successfully!")
        print("🎯 The Ensemble Model 2 is ready to use in the Streamlit app.")
    else:
        print("\n❌ Some tests failed!")
        sys.exit(1)
