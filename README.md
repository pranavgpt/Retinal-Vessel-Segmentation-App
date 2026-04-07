<<<<<<< HEAD
# Retinal-Vessel-Segmentation-App
Automatically segments blood vessels in retinal fundus images using advanced AI models
=======
# Retinal Vessel Segmentation App

A Streamlit web app to run your trained retinal vessel segmentation models (DeepLabV3, UTNet, SA-UNet, R2U-Net, UNet++) on new images.

## What it does
- Upload a retina image (PNG/JPG)
- Choose a model from your saved `.pth` files (single-select)
- Optional: apply CLAHE preprocessing to boost local contrast
- Get a binary vessel mask and an overlay on the original image
- Download mask and overlay

## Project layout
```
Major Project/
├── app/
│   ├── streamlit_app.py                # Streamlit UI (dropdowns, upload, results)
│   └── core/
│       ├── models.py                   # Model builders + checkpoint loading
│       ├── preprocessing.py            # Resize/normalize + optional CLAHE
│       ├── postprocessing.py           # Threshold + morphology + overlay
│       └── inference.py                # End-to-end inference glue
├── *.pth                               # Your trained checkpoints live here
├── requirements.txt
└── README.md
```

## Requirements
- Windows recommended with an NVIDIA GPU (RTX 3060 Laptop detected)
- Python 3.12 (as per your Jupyter kernel)
- CUDA-enabled PyTorch build for GPU acceleration

## Installation
1) Install PyTorch with CUDA (choose the right command from https://pytorch.org/get-started/locally/)
   Example (CUDA 12.1 wheels):
   ```powershell
   python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   ```

2) Install the rest of the dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```

## Run the app
From the project root:
```powershell
streamlit run app/streamlit_app.py
```
It will open in your browser (or show a local URL to click).

## Using the app
- **Model Selection**: lists supported models inferred from your `.pth` filenames
  - UTNet / FINE-TUNING UTNET / SA-UNet / R2UNet: optimized for retinal vessel segmentation
  - DeepLabV3 / UNet++ / Attention U-Net: additional model options
- **Visualization Options**:
  - None: standard pipeline
  - Show Overlay: display green vessel predictions overlaid on the original image
  - CLAHE Preprocessing: apply contrast-limited adaptive histogram equalization
- **Threshold**: adjust vessel detection sensitivity (0.01–0.9, lower values detect more vessels)
- **Automatic Sizing**: all uploaded images are automatically resized to 512×512 for optimal model performance, then results are scaled back to original dimensions

## Notes on checkpoints
- DeepLabV3 is recreated via torchvision, then weights are loaded from `DEEPLABV3_OPTIMIZED.pth` (`model_state_dict`).
- UTNet / R2U-Net / SA-UNet / UNet++: there can be architecture variations.
  - If a checkpoint shows a non-strict load warning, we will port the exact classes from `Retinal.ipynb` into `app/core/models.py`.
  - This guarantees 1:1 loading and removes warnings.

## Troubleshooting

### PyTorch + Streamlit Compatibility Issue
If you get errors like:
```
RuntimeError: Tried to instantiate class '__path__._path', but it does not exist!
RuntimeError: no running event loop
```

**Solution**: The `.streamlit/config.toml` file is already configured to disable the file watcher that causes this conflict. If you still have issues, run:
```powershell
python -m streamlit run app/streamlit_app.py --server.fileWatcherType=none
```

Or use the provided batch file:
```powershell
run_app.bat
```

### Other Issues
- If `segmentation_models_pytorch` import fails:
  ```powershell
  python -m pip install segmentation-models-pytorch timm
  ```
- If GPU isn’t used, ensure you installed a CUDA-enabled PyTorch and `torch.cuda.is_available()` returns True.
- For large images, try a bigger Inference Size or adjust the threshold.

## Next steps (optional)
- Add a FastAPI backend for production endpoints: `/predict`, `/models`, `/health`.
- Add an Ensemble option to average predictions from multiple models.
>>>>>>> 4e5ea73 (Initial commit: App structure, notebooks, and configuration)
