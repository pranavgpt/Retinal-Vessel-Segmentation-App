# Ensemble Model 2 Implementation

## Overview
Successfully implemented and integrated a new ensemble model **"Ensemble Model 2"** that combines UTNet + R2U-Net + DeepLabV3 for enhanced retinal vessel segmentation performance.

## Model Details

### Architecture
- **UTNet**: U-Net with Transformer blocks for global context
- **R2U-Net**: Recurrent Residual U-Net for complex vessel patterns
- **DeepLabV3**: Multi-scale semantic segmentation with ASPP

### Performance (from Retinal.ipynb)
- **F1 Score**: 0.7095
- **IoU**: 0.5498  
- **AUC**: 0.9436

### Checkpoint Information
- **File**: `Ensemble_Model_UT_R2_DL.pth`
- **Size**: 330.0 MB
- **Format**: State dict format with individual model states
- **Components**: 
  - `utnet_state`: UTNet model weights
  - `r2unet_state`: R2U-Net model weights  
  - `deeplab_state`: DeepLabV3 model weights

## Implementation Details

### 1. Core Ensemble Model (`app/core/ensemble_models.py`)

#### New Class: `EnsembleModelUTR2DL`
```python
class EnsembleModelUTR2DL(nn.Module):
    """
    Ensemble Model UT_R2_DL: UTNet + R2U-Net + DeepLabV3
    Based on the notebook implementation with F1: 0.7095, IoU: 0.5498, AUC: 0.9436
    """
```

#### Key Methods:
- `load_from_ensemble_checkpoint_utr2dl()`: Loads from saved ensemble checkpoint
- `load_from_checkpoints_utr2dl()`: Loads from individual model checkpoints
- `_load_individual_models_utr2dl()`: Internal method for loading individual models

#### Loading Strategy:
1. **Primary**: Load from individual checkpoints for better compatibility
   - `UTNET_1.pth` → UTNet
   - `R2UNET_7.pth` → R2U-Net  
   - `DEEPLABV3_OPTIMIZED.pth` → DeepLabV3 (preferred)
   - `best_deeplabv3_model.pth` → DeepLabV3 (fallback)

2. **Fallback**: Load from ensemble checkpoint if individual files not found

### 2. Streamlit Integration (`app/streamlit_app.py`)

#### Model Detection:
```python
ENSEMBLE_MODEL_UTR2DL_CKPT = PROJECT_ROOT / "Ensemble_Model_UT_R2_DL.pth"

if ENSEMBLE_MODEL_UTR2DL_CKPT.exists():
    available_models.append("Ensemble Model UT_R2_DL")
    model_paths["Ensemble Model UT_R2_DL"] = ENSEMBLE_MODEL_UTR2DL_CKPT
```

#### Model Loading:
```python
@st.cache_resource(show_spinner=False)
def load_ensemble_model_cached(name: str, ckpt_path: Path, device: torch.device):
    model = build_ensemble_model(name, device=device)
    
    if name == "Ensemble Model UT_R2_DL":
        model.load_from_ensemble_checkpoint_utr2dl(ckpt_path)
    else:
        model.load_from_ensemble_checkpoint(ckpt_path)
    
    return model, None
```

#### Default Parameters:
- **Threshold**: 0.2 (higher for ensemble averaging)
- **Normalization**: "zero_center_0.5"
- **Intensity-based visualization**: True (user preference)

### 3. Factory Function Update
```python
def build_ensemble_model(name: str, device: torch.device = None) -> nn.Module:
    if name == "EnsembleModel1" or name == "Ensemble Model 1":
        return EnsembleModel1(device=device)
    elif name == "EnsembleModelUTR2DL" or name == "Ensemble Model UT_R2_DL":
        return EnsembleModelUTR2DL(device=device)
    else:
        raise ValueError(f"Unknown ensemble model: {name}")
```

### 4. Documentation Updates

#### Information File (`information.txt`)
```
Ensemble Model UT_R2_DL       Ensemble_Model_UT_R2_DL.pth
```

#### UI Description (`streamlit_app.py`)
```
• **Ensemble Model UT_R2_DL**: Combines UTNet + R2U-Net + DeepLabV3 for robust vessel detection
```

## Integration with Existing Infrastructure

### Automatic Routing
The existing inference pipeline automatically detects ensemble models and routes them to the appropriate inference function:

```python
# In app/core/inference.py
if hasattr(model, '__class__') and 'Ensemble' in model.__class__.__name__:
    return run_ensemble_inference(...)
```

### Ensemble-Specific Processing
- Uses `ensemble_inference.py` for specialized probability handling
- No sigmoid application (ensemble already returns probabilities)
- Optimized thresholding for ensemble outputs

## Testing

### Comprehensive Test Suite (`test_ensemble_utr2dl.py`)
1. ✅ Model creation
2. ✅ Checkpoint loading  
3. ✅ Forward pass
4. ✅ Streamlit integration
5. ✅ Inference pipeline

### Test Results
- All tests pass successfully
- Model loads correctly from both individual and ensemble checkpoints
- Forward pass produces expected output shape: `[1, 1, 512, 512]`
- Output range: `[0.0000, 0.5341]` (valid probability range)
- Streamlit integration works seamlessly

## Usage

### In Streamlit App
1. Launch the app: `streamlit run app/streamlit_app.py`
2. Select "Ensemble Model UT_R2_DL" from the dropdown
3. Upload a retinal image
4. Adjust threshold (default: 0.2)
5. Run segmentation

### Programmatic Usage
```python
from core.ensemble_models import build_ensemble_model
from pathlib import Path
import torch

# Create model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = build_ensemble_model('Ensemble Model UT_R2_DL', device=device)

# Load checkpoint
checkpoint_path = Path('Ensemble_Model_UT_R2_DL.pth')
model.load_from_ensemble_checkpoint_utr2dl(checkpoint_path)

# Run inference
output = model(input_tensor)  # [B, 1, 512, 512]
```

## Benefits

### Performance
- **Higher accuracy**: F1: 0.7095 vs individual models
- **Robust predictions**: Combines strengths of 3 different architectures
- **Better generalization**: Ensemble reduces overfitting

### Architecture Diversity
- **UTNet**: Global context via transformers
- **R2U-Net**: Recurrent feature refinement  
- **DeepLabV3**: Multi-scale feature extraction

### User Experience
- **Seamless integration**: Works with existing UI
- **Automatic detection**: No code changes needed for basic usage
- **Optimized defaults**: Pre-configured parameters for best results

## Files Modified

1. `app/core/ensemble_models.py` - Added EnsembleModelUTR2DL class
2. `app/streamlit_app.py` - Added model detection and loading
3. `information.txt` - Added model documentation
4. `test_ensemble_utr2dl.py` - Created comprehensive test suite
5. `ENSEMBLE_UTR2DL_IMPLEMENTATION.md` - This documentation

## Conclusion

The Ensemble Model UT_R2_DL has been successfully implemented and integrated into the retinal vessel segmentation application. It provides enhanced accuracy through the combination of three complementary deep learning architectures and is ready for production use.
