"""
Ensemble models for retinal vessel segmentation.
Based on the implementation from Retinal.ipynb notebook.
"""

import torch
import torch.nn as nn
from typing import List, Optional
from pathlib import Path


class EnsembleMean(nn.Module):
    """
    Wrapper module which holds base models and returns average probability map (sigmoid applied).
    Usage: ensemble = EnsembleMean(list_of_models); preds = ensemble(images)
    """
    def __init__(self, models: List[nn.Module]):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x):
        # Accumulate probabilities
        probs = None
        for m in self.models:
            out = m(x)  # Assume model outputs logits or single-channel mask
            
            # Handle DeepLabV3 dict output format
            if isinstance(out, dict) and "out" in out:
                out = out["out"]
            
            # If output has 2 channels (e.g., class channel), try to take channel 1
            if out.dim() == 4 and out.shape[1] > 1:
                out = out[:, 1:2, :, :]  # Keep channel 1 as foreground
            
            out = torch.sigmoid(out)
            
            if probs is None:
                probs = out
            else:
                probs = probs + out
        
        probs = probs / len(self.models)
        return probs


class EnsembleModel1(nn.Module):
    """
    Ensemble Model 1: Fine-tuned UTNet + SA-UNet + DeepLabV3+
    Based on the notebook implementation with F1: 0.7035, IoU: 0.5426, AUC: 0.9447
    """
    def __init__(self, device: torch.device = None):
        super().__init__()
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        # Initialize individual models
        self.fine_utnet = None
        self.sa_unet = None
        self.deeplabv3_plus = None

        # Ensemble wrapper
        self.ensemble = None


class EnsembleModelUTR2DL(nn.Module):
    """
    Ensemble Model UT_R2_DL: UTNet + R2U-Net + DeepLabV3
    Based on the notebook implementation with F1: 0.7095, IoU: 0.5498, AUC: 0.9436
    """
    def __init__(self, device: torch.device = None):
        super().__init__()
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        # Initialize individual models
        self.utnet = None
        self.r2unet = None
        self.deeplabv3 = None

        # Ensemble wrapper
        self.ensemble = None
        
    def _load_individual_models(self, 
                               fine_utnet_path: Path,
                               sa_unet_path: Path, 
                               deeplabv3_plus_path: Path):
        """Load individual model checkpoints"""
        from .models import build_model, load_checkpoint
        
        print("Loading Fine-tuned UTNet (original UTNet architecture)...")
        # Use UTNet (not FINE-TUNING UTNET) to match notebook implementation
        self.fine_utnet = build_model("UTNet", out_channels=1)
        self.fine_utnet, _ = load_checkpoint(self.fine_utnet, fine_utnet_path, self.device)
        self.fine_utnet.eval()
        
        print("Loading SA-UNet...")
        self.sa_unet = build_model("SA_UNet", out_channels=1)
        self.sa_unet, _ = load_checkpoint(self.sa_unet, sa_unet_path, self.device)
        self.sa_unet.eval()
        
        print("Loading DeepLabV3 (original, not DeepLabV3+)...")
        # Use DeepLabV3 (not DeepLabV3+) to match notebook implementation
        deeplabv3_optimized_path = Path("E:/Coding/Jupyter/Major Project/DEEPLABV3_OPTIMIZED.pth")
        
        if deeplabv3_optimized_path.exists():
            # Use original DeepLabV3 with DEEPLABV3_OPTIMIZED.pth (matches notebook exactly)
            print("Using DEEPLABV3_OPTIMIZED.pth (matches notebook implementation)")
            self.deeplabv3_plus = build_model("DeepLabV3", out_channels=1)
            # Load with model_state_dict wrapper as in notebook
            checkpoint = torch.load(str(deeplabv3_optimized_path), map_location=self.device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.deeplabv3_plus.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.deeplabv3_plus.load_state_dict(checkpoint)
            self.deeplabv3_plus.to(self.device).eval()
        else:
            # Fallback to DeepLabV3+ with best_deeplabv3_model.pth
            print("DEEPLABV3_OPTIMIZED.pth not found, using best_deeplabv3_model.pth as fallback")
            self.deeplabv3_plus = build_model("DeepLabV3+", out_channels=1)
            self.deeplabv3_plus, _ = load_checkpoint(self.deeplabv3_plus, deeplabv3_plus_path, self.device)
            self.deeplabv3_plus.eval()
        
        # Create ensemble
        models = [self.fine_utnet, self.sa_unet, self.deeplabv3_plus]
        self.ensemble = EnsembleMean(models).to(self.device)
        
        print("✅ Ensemble Model 1 loaded successfully.")

    def forward(self, x):
        """Forward pass through ensemble"""
        if self.ensemble is None:
            raise RuntimeError("Ensemble not initialized. Call load_from_ensemble_checkpoint() or load_from_checkpoints() first.")
        return self.ensemble(x)


    
    def load_from_checkpoints(self, 
                             fine_utnet_path: Path,
                             sa_unet_path: Path,
                             deeplabv3_plus_path: Path):
        """Load ensemble from individual model checkpoints"""
        self._load_individual_models(fine_utnet_path, sa_unet_path, deeplabv3_plus_path)
        
    def load_from_ensemble_checkpoint(self, ensemble_path: Path):
        """Load ensemble from saved ensemble checkpoint (Ensemble_Model_1.pth)"""
        print(f"Loading ensemble from {ensemble_path}...")
        
        # Instead of loading from the potentially incompatible ensemble checkpoint,
        # load from individual model checkpoints for better compatibility
        project_root = ensemble_path.parent
        
        fine_utnet_path = project_root / "Fine_Utnet_2.pth"
        sa_unet_path = project_root / "SA-UNet_3.pth"
        deeplabv3_plus_path = project_root / "best_deeplabv3_model.pth"
        
        if all(p.exists() for p in [fine_utnet_path, sa_unet_path, deeplabv3_plus_path]):
            print("Loading from individual checkpoints for better compatibility...")
            self.load_from_checkpoints(fine_utnet_path, sa_unet_path, deeplabv3_plus_path)
        else:
            # Fallback to ensemble checkpoint (may have compatibility issues)
            print("Individual checkpoints not found, trying ensemble checkpoint...")
            checkpoint = torch.load(str(ensemble_path), map_location=self.device)
            
            if isinstance(checkpoint, dict) and "utnet_state" in checkpoint:
                # Load from ensemble state dict format (as in notebook)
                from .models import build_model
                
                print("Loading Fine-tuned UTNet (original UTNet architecture)...")
                # Use UTNet (not FINE-TUNING UTNET) to match notebook
                self.fine_utnet = build_model("UTNet", out_channels=1)
                self.fine_utnet.load_state_dict(checkpoint["utnet_state"])
                self.fine_utnet.to(self.device).eval()
                
                print("Loading SA-UNet...")
                self.sa_unet = build_model("SA_UNet", out_channels=1)
                self.sa_unet.load_state_dict(checkpoint["sa_unet_state"])
                self.sa_unet.to(self.device).eval()
                
                print("Loading DeepLabV3 (original architecture)...")
                try:
                    # Use DeepLabV3 (not DeepLabV3+) to match notebook
                    self.deeplabv3_plus = build_model("DeepLabV3", out_channels=1)
                    self.deeplabv3_plus.load_state_dict(checkpoint["deeplab_state"], strict=False)
                    self.deeplabv3_plus.to(self.device).eval()
                    print("✅ DeepLabV3 loaded with relaxed constraints")
                except Exception as e:
                    print(f"⚠️  DeepLabV3+ loading failed: {e}")
                    print("   Ensemble will work with Fine-tuned UTNet + SA-UNet only")
                    self.deeplabv3_plus = None
                
                # Create ensemble (with or without DeepLabV3+)
                models = [self.fine_utnet, self.sa_unet]
                if self.deeplabv3_plus is not None:
                    models.append(self.deeplabv3_plus)
                
                self.ensemble = EnsembleMean(models).to(self.device)
                
                print("✅ Ensemble Model 1 loaded from ensemble checkpoint.")
            else:
                raise ValueError(f"Invalid ensemble checkpoint format: {type(checkpoint)}")




class EnsembleModelUTR2DL(nn.Module):
    """
    Ensemble Model UT_R2_DL: UTNet + R2U-Net + DeepLabV3
    Based on the notebook implementation with F1: 0.7095, IoU: 0.5498, AUC: 0.9436
    """
    def __init__(self, device: torch.device = None):
        super().__init__()
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        # Initialize individual models for UT_R2_DL
        self.utnet = None
        self.r2unet = None
        self.deeplabv3 = None

        # Ensemble wrapper
        self.ensemble = None

    def _load_individual_models_utr2dl(self,
                                       utnet_path: Path,
                                       r2unet_path: Path,
                                       deeplabv3_path: Path):
        """Load individual model checkpoints for UT_R2_DL ensemble"""
        from .models import build_model, load_checkpoint

        print("Loading UTNet...")
        # Use UTNet (original architecture) to match notebook implementation
        self.utnet = build_model("UTNet", out_channels=1)
        self.utnet, _ = load_checkpoint(self.utnet, utnet_path, self.device)
        self.utnet.eval()

        print("Loading R2U-Net...")
        self.r2unet = build_model("R2UNet", out_channels=1)
        self.r2unet, _ = load_checkpoint(self.r2unet, r2unet_path, self.device)
        self.r2unet.eval()

        print("Loading DeepLabV3...")
        # Try DEEPLABV3_OPTIMIZED.pth first, fallback to best_deeplabv3_model.pth
        deeplabv3_optimized_path = deeplabv3_path.parent / "DEEPLABV3_OPTIMIZED.pth"
        if deeplabv3_optimized_path.exists():
            print("Using DEEPLABV3_OPTIMIZED.pth")
            # Load the optimized checkpoint which has model_state_dict format
            checkpoint = torch.load(str(deeplabv3_optimized_path), map_location=self.device)
            self.deeplabv3 = build_model("DeepLabV3", out_channels=1)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.deeplabv3.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.deeplabv3.load_state_dict(checkpoint)
            self.deeplabv3.to(self.device).eval()
        else:
            print("DEEPLABV3_OPTIMIZED.pth not found, using best_deeplabv3_model.pth as fallback")
            self.deeplabv3 = build_model("DeepLabV3+", out_channels=1)
            self.deeplabv3, _ = load_checkpoint(self.deeplabv3, deeplabv3_path, self.device)
            self.deeplabv3.eval()

        # Create ensemble
        models = [self.utnet, self.r2unet, self.deeplabv3]
        self.ensemble = EnsembleMean(models).to(self.device)

        print("✅ Ensemble Model UT_R2_DL loaded successfully.")

    def load_from_checkpoints_utr2dl(self,
                                     utnet_path: Path,
                                     r2unet_path: Path,
                                     deeplabv3_path: Path):
        """Load UT_R2_DL ensemble from individual model checkpoints"""
        self._load_individual_models_utr2dl(utnet_path, r2unet_path, deeplabv3_path)

    def load_from_ensemble_checkpoint_utr2dl(self, ensemble_path: Path):
        """Load UT_R2_DL ensemble from saved ensemble checkpoint (Ensemble_Model_UT_R2_DL.pth)"""
        print(f"Loading UT_R2_DL ensemble from {ensemble_path}...")

        # Try to load from individual model checkpoints first for better compatibility
        project_root = ensemble_path.parent

        utnet_path = project_root / "UTNET_1.pth"
        r2unet_path = project_root / "R2UNET_7.pth"
        deeplabv3_optimized_path = project_root / "DEEPLABV3_OPTIMIZED.pth"
        deeplabv3_fallback_path = project_root / "best_deeplabv3_model.pth"

        # Use optimized DeepLabV3 if available, otherwise fallback
        deeplabv3_path = deeplabv3_optimized_path if deeplabv3_optimized_path.exists() else deeplabv3_fallback_path

        if all(p.exists() for p in [utnet_path, r2unet_path, deeplabv3_path]):
            print("Loading from individual checkpoints for better compatibility...")
            self.load_from_checkpoints_utr2dl(utnet_path, r2unet_path, deeplabv3_path)
        else:
            # Fallback to ensemble checkpoint (may have compatibility issues)
            print("Individual checkpoints not found, trying ensemble checkpoint...")
            checkpoint = torch.load(str(ensemble_path), map_location=self.device)

            if isinstance(checkpoint, dict) and "utnet_state" in checkpoint:
                # Load from ensemble state dict format (as in notebook)
                from .models import build_model

                print("Loading UTNet...")
                self.utnet = build_model("UTNet", out_channels=1)
                self.utnet.load_state_dict(checkpoint["utnet_state"])
                self.utnet.to(self.device).eval()

                print("Loading R2U-Net...")
                self.r2unet = build_model("R2UNet", out_channels=1)
                self.r2unet.load_state_dict(checkpoint["r2unet_state"])
                self.r2unet.to(self.device).eval()

                print("Loading DeepLabV3...")
                try:
                    # Use DeepLabV3 (not DeepLabV3+) to match notebook
                    self.deeplabv3 = build_model("DeepLabV3", out_channels=1)
                    self.deeplabv3.load_state_dict(checkpoint["deeplab_state"], strict=False)
                    self.deeplabv3.to(self.device).eval()
                    print("✅ DeepLabV3 loaded with relaxed constraints")
                except Exception as e:
                    print(f"⚠️  DeepLabV3 loading failed: {e}")
                    print("   Ensemble will work with UTNet + R2U-Net only")
                    self.deeplabv3 = None

                # Create ensemble (with or without DeepLabV3)
                models = [self.utnet, self.r2unet]
                if self.deeplabv3 is not None:
                    models.append(self.deeplabv3)

                self.ensemble = EnsembleMean(models).to(self.device)

                print("✅ Ensemble Model UT_R2_DL loaded from ensemble checkpoint.")
            else:
                raise ValueError(f"Invalid ensemble checkpoint format: {type(checkpoint)}")

    def forward(self, x):
        """Forward pass through UT_R2_DL ensemble"""
        if self.ensemble is None:
            raise RuntimeError("Ensemble not initialized. Call load_from_ensemble_checkpoint_utr2dl() or load_from_checkpoints_utr2dl() first.")
        return self.ensemble(x)


def build_ensemble_model(name: str, device: torch.device = None) -> nn.Module:
    """
    Build ensemble model by name.
    
    Args:
        name: Ensemble model name ("EnsembleModel1")
        device: Device to load model on
        
    Returns:
        Ensemble model instance
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if name == "EnsembleModel1" or name == "Ensemble Model 1":
        return EnsembleModel1(device=device)
    elif name == "EnsembleModelUTR2DL" or name == "Ensemble Model UT_R2_DL" or name == "Ensemble Model 2":
        return EnsembleModelUTR2DL(device=device)
    else:
        raise ValueError(f"Unknown ensemble model: {name}")


def evaluate_ensemble(models: List[nn.Module], 
                     dataloader, 
                     device: torch.device, 
                     threshold: float = 0.5):
    """
    Evaluate ensemble performance across multiple segmentation models.
    Uses averaged sigmoid probabilities -> binary mask via threshold.
    Based on the notebook implementation.
    """
    import numpy as np
    from tqdm import tqdm
    from sklearn.metrics import f1_score, jaccard_score, roc_auc_score
    
    print("🔍 Evaluating Ensemble...")
    for m in models:
        m.eval()

    all_probs = []  # Store continuous predictions for AUC
    all_labels = []

    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc="Inference"):
            images, masks = images.to(device), masks.to(device)

            preds = []
            for model in models:
                out = model(images)
                if isinstance(out, dict) and "out" in out:  # DeepLabV3 case
                    out = out["out"]
                preds.append(torch.sigmoid(out))

            # Average probabilities
            avg_pred = torch.mean(torch.stack(preds), dim=0)

            # Store continuous & binary
            all_probs.extend(avg_pred.cpu().numpy().flatten())
            all_labels.extend(masks.cpu().numpy().flatten())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    # ✅ Binarize predictions for F1/IoU
    bin_preds = (all_probs > threshold).astype(np.uint8)
    bin_labels = (all_labels > threshold).astype(np.uint8)

    # ✅ Compute metrics safely
    f1 = f1_score(bin_labels, bin_preds, zero_division=1)
    iou = jaccard_score(bin_labels, bin_preds, zero_division=1)
    auc = roc_auc_score(bin_labels, all_probs)

    print("\n🏁 Ensemble Results")
    print(f"F1 Score (Dice): {f1:.4f}")
    print(f"IoU Score:       {iou:.4f}")
    print(f"AUC-ROC:         {auc:.4f}")

    return f1, iou, auc
