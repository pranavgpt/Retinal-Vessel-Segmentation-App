import os
import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import segmentation_models_pytorch as smp
except Exception:  # pragma: no cover
    smp = None  # Will warn at runtime if models require it

try:
    from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
except ImportError:
    deeplabv3_resnet50 = None
    DeepLabV3_ResNet50_Weights = None

# -----------------------------
# Common Building Blocks
# -----------------------------

class RRCNN_block(nn.Module):
    """Recurrent Residual CNN Block for R2UNet"""
    def __init__(self, in_ch, out_ch, t=2):
        super(RRCNN_block, self).__init__()
        self.RCNN = nn.Sequential(
            Recurrent_block(out_ch, t=t),
            Recurrent_block(out_ch, t=t)
        )
        self.Conv_1x1 = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x = self.Conv_1x1(x)
        x1 = self.RCNN(x)
        return x + x1


class Recurrent_block(nn.Module):
    """Recurrent Block for RRCNN"""
    def __init__(self, ch_out, t=2):
        super(Recurrent_block, self).__init__()
        self.t = t
        self.ch_out = ch_out
        self.conv = nn.Sequential(
            nn.Conv2d(ch_out, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        for i in range(self.t):
            if i == 0:
                x1 = self.conv(x)
            x1 = self.conv(x + x1)
        return x1


# -----------------------------
# UTNet Implementation
# -----------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super(ConvBlock, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class AttentionGate(nn.Module):
    def __init__(self, in_channels, gating_channels, inter_channels):
        super(AttentionGate, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(gating_channels, inter_channels, 1),
            nn.BatchNorm2d(inter_channels)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, 1),
            nn.BatchNorm2d(inter_channels)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, 1),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x, g):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super(UpBlock, self).__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.att = AttentionGate(skip_channels, out_channels, out_channels // 2)
        self.conv = ConvBlock(in_channels=skip_channels + out_channels, out_channels=out_channels)
        
    def forward(self, x, skip):
        x = self.up(x)
        skip = self.att(skip, x)
        x = torch.cat((x, skip), dim=1)
        return self.conv(x)


# -----------------------------
# FineTunedUTNet Implementation
# -----------------------------
class FineTunedUTNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, base_filters=32):
        super(FineTunedUTNet, self).__init__()
        filters = [base_filters, base_filters*2, base_filters*4, base_filters*8]

        self.enc1 = ConvBlock(in_channels, filters[0])
        self.enc2 = ConvBlock(filters[0], filters[1])
        self.enc3 = ConvBlock(filters[1], filters[2])
        self.enc4 = ConvBlock(filters[2], filters[3])

        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(filters[3], filters[3]*2)

        self.up4 = UpBlock(filters[3]*2, filters[3], filters[3])
        self.up3 = UpBlock(filters[3], filters[2], filters[2])
        self.up2 = UpBlock(filters[2], filters[1], filters[1])
        self.up1 = UpBlock(filters[1], filters[0], filters[0])

        self.final_conv = nn.Conv2d(filters[0], out_channels, kernel_size=1)

    def forward(self, x):
        # Store original size for final interpolation if needed
        orig_h, orig_w = x.shape[2], x.shape[3]

        # Pad input to be divisible by 16 (4 pooling layers: 2^4 = 16)
        pad_h = (16 - orig_h % 16) % 16
        pad_w = (16 - orig_w % 16) % 16
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b, e4)
        d3 = self.up3(d4, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)

        out = self.final_conv(d1)

        # Crop back to original size if we padded
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :orig_h, :orig_w]

        return out


# -----------------------------
# Model loading functions
# -----------------------------
# Removed duplicate build_model function - using the comprehensive one below


def find_available_models(weights_dir: Path) -> Dict[str, Path]:
    """
    Scan a directory for .pth files and map them to supported model names.
    """
    candidates: Dict[str, Path] = {}
    
    # Check for specific model checkpoints
    for p in weights_dir.glob("*.pth"):
        if "UTNET_1" in p.name:
            candidates["UTNet"] = p
        elif "Fine_Utnet_2" in p.name:
            candidates["FINE-TUNING UTNET"] = p
        elif "SA-UNet_3" in p.name:
            candidates["SA_UNet"] = p
        elif "R2UNET_7" in p.name:
            candidates["R2UNet"] = p
    
    return candidates


def peek_out_channels(ckpt_path: Path) -> int:
    """
    Load a checkpoint on CPU and try to infer the number of output channels.
    Returns 1 if unsure.
    """
    try:
        obj = torch.load(str(ckpt_path), map_location="cpu")
        if isinstance(obj, dict) and "final_conv.weight" in obj:
            return obj["final_conv.weight"].shape[0]
    except Exception:
        pass
    return 1


def load_checkpoint(model: nn.Module, ckpt_path: Path, device: torch.device) -> Tuple[nn.Module, Optional[str]]:
    """
    Load weights into model. Returns (model, warning_message_if_any).
    """
    warn: Optional[str] = None
    try:
        checkpoint = torch.load(str(ckpt_path), map_location=device)
        model.load_state_dict(checkpoint)
    except Exception as e:
        try:
            # Try non-strict loading as fallback
            missing, unexpected = model.load_state_dict(checkpoint, strict=False)
            warn = f"Loaded with non-strict match (missing={len(missing)}, unexpected={len(unexpected)})"
        except Exception as e:
            warn = f"Failed to load checkpoint: {e}"
    
    model.to(device).eval()
    return model, warn


class R2UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, t=2):
        super().__init__()
        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.Conv1 = RRCNN_block(in_channels, 64, t=t)
        self.Conv2 = RRCNN_block(64, 128, t=t)
        self.Conv3 = RRCNN_block(128, 256, t=t)
        self.Conv4 = RRCNN_block(256, 512, t=t)
        self.Conv5 = RRCNN_block(512, 1024, t=t)

        self.Up5 = self.Up
        self.Up_conv5 = RRCNN_block(1024 + 512, 512, t=t)

        self.Up4 = self.Up
        self.Up_conv4 = RRCNN_block(512 + 256, 256, t=t)

        self.Up3 = self.Up
        self.Up_conv3 = RRCNN_block(256 + 128, 128, t=t)

        self.Up2 = self.Up
        self.Up_conv2 = RRCNN_block(128 + 64, 64, t=t)

        self.Conv_1x1 = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        x1 = self.Conv1(x)

        x2 = self.Maxpool(x1)
        x2 = self.Conv2(x2)

        x3 = self.Maxpool(x2)
        x3 = self.Conv3(x3)

        x4 = self.Maxpool(x3)
        x4 = self.Conv4(x4)

        x5 = self.Maxpool(x4)
        x5 = self.Conv5(x5)

        d5 = self.Up5(x5)
        d5 = torch.cat((x4, d5), dim=1)
        d5 = self.Up_conv5(d5)

        d4 = self.Up4(d5)
        d4 = torch.cat((x3, d4), dim=1)
        d4 = self.Up_conv4(d4)

        d3 = self.Up3(d4)
        d3 = torch.cat((x2, d3), dim=1)
        d3 = self.Up_conv3(d3)

        d2 = self.Up2(d3)
        d2 = torch.cat((x1, d2), dim=1)
        d2 = self.Up_conv2(d2)

        out = self.Conv_1x1(d2)
        return out

# -----------------------------
# R2UNet (user's trained variant; key names match checkpoint)
# -----------------------------
class R2UNet_Custom(nn.Module):
    def __init__(self, img_ch=3, output_ch=1, t=2):
        super().__init__()
        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Up = nn.Upsample(scale_factor=2)

        self.RRCNN1 = RRCNN_block_v2(img_ch, 64, t)
        self.RRCNN2 = RRCNN_block_v2(64, 128, t)
        self.RRCNN3 = RRCNN_block_v2(128, 256, t)
        self.RRCNN4 = RRCNN_block_v2(256, 512, t)
        self.RRCNN5 = RRCNN_block_v2(512, 1024, t)

        self.Up5 = nn.Conv2d(1024, 512, kernel_size=1)
        self.Up_RRCNN4 = RRCNN_block_v2(1024, 512, t)

        self.Up4 = nn.Conv2d(512, 256, kernel_size=1)
        self.Up_RRCNN3 = RRCNN_block_v2(512, 256, t)

        self.Up3 = nn.Conv2d(256, 128, kernel_size=1)
        self.Up_RRCNN2 = RRCNN_block_v2(256, 128, t)

        self.Up2 = nn.Conv2d(128, 64, kernel_size=1)
        self.Up_RRCNN1 = RRCNN_block_v2(128, 64, t)

        self.Conv_1x1 = nn.Conv2d(64, output_ch, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x1 = self.RRCNN1(x)
        x2 = self.Maxpool(x1)
        x2 = self.RRCNN2(x2)

        x3 = self.Maxpool(x2)
        x3 = self.RRCNN3(x3)

        x4 = self.Maxpool(x3)
        x4 = self.RRCNN4(x4)

        x5 = self.Maxpool(x4)
        x5 = self.RRCNN5(x5)

        d5 = self.Up(x5)
        d5 = self.Up5(d5)
        d5 = torch.cat((x4, d5), dim=1)
        d5 = self.Up_RRCNN4(d5)

        d4 = self.Up(d5)
        d4 = self.Up4(d4)
        d4 = torch.cat((x3, d4), dim=1)
        d4 = self.Up_RRCNN3(d4)

        d3 = self.Up(d4)
        d3 = self.Up3(d3)
        d3 = torch.cat((x2, d3), dim=1)
        d3 = self.Up_RRCNN2(d3)

        d2 = self.Up(d3)
        d2 = self.Up2(d2)
        d2 = torch.cat((x1, d2), dim=1)
        d2 = self.Up_RRCNN1(d2)

        out = self.Conv_1x1(d2)
        return out

# -----------------------------
# SA-UNet wrapper (smp.Unet)
# -----------------------------
class SA_UNet(nn.Module):
    def __init__(self, encoder_name: str = "resnet34", encoder_weights: Optional[str] = None,
                 in_channels: int = 3, out_channels: int = 1):
        super().__init__()
        if smp is None:
            raise RuntimeError("segmentation_models_pytorch is not installed. Install it to use SA_UNet.")
        self.model = smp.Unet(encoder_name=encoder_name,
                              encoder_weights=encoder_weights,
                              in_channels=in_channels,
                              classes=out_channels,
                              activation=None)

    def forward(self, x):
        return self.model(x)


# Note: Duplicate class definitions removed - using the ones defined above

# -----------------------------
# Fine-Tuning UTNet (Transformer variant from notebook)
# -----------------------------
class ConvBlockFT2(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class UpBlockFT2(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = ConvBlockFT2(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class TransformerBlockFT2(nn.Module):
    def __init__(self, dim, heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        B, C, H, W = x.shape
        x_flat = x.view(B, C, -1).transpose(1, 2)  # [B, HW, C]
        attn_out, _ = self.attn(x_flat, x_flat, x_flat)
        x = self.norm1(attn_out + x_flat)
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        x = x.transpose(1, 2).view(B, C, H, W)
        return x


class FineTuningUTNet(nn.Module):
    def __init__(self, in_ch: int = 3, out_ch: int = 1):
        super().__init__()
        self.enc1 = ConvBlockFT2(in_ch, 64)
        self.enc2 = ConvBlockFT2(64, 128)
        self.enc3 = ConvBlockFT2(128, 256)
        self.enc4 = ConvBlockFT2(256, 512)

        self.pool = nn.MaxPool2d(2)
        self.trans = TransformerBlockFT2(512)

        self.up3 = UpBlockFT2(512, 256)
        self.up2 = UpBlockFT2(256, 128)
        self.up1 = UpBlockFT2(128, 64)

        self.final = nn.Conv2d(64, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        bridge = self.trans(e4)

        d3 = self.up3(bridge, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)

        return self.final(d1)

# -----------------------------
# SA-UNet (user's R2U-Net style variant from notebook)
# -----------------------------
class RRCNN_block_v2(nn.Module):
    def __init__(self, in_ch, out_ch, t=2):
        super().__init__()
        self.Conv_1x1 = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0)
        self.RCNN = nn.Sequential(*[
            nn.Sequential(
                nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            ) for _ in range(t)
        ])

    def forward(self, x):
        x1 = self.Conv_1x1(x)
        x2 = self.RCNN(x1)
        return x1 + x2


class SA_UNet_Custom(nn.Module):
    """SA-UNet using segmentation_models_pytorch with SCSE attention - matches the notebook implementation"""
    def __init__(self, encoder_name="resnet34", encoder_weights=None, in_channels=3, out_channels=1):
        super(SA_UNet_Custom, self).__init__()
        
        if smp is None:
            raise ImportError("segmentation_models_pytorch is required for SA_UNet but not installed")
        
        # This matches the exact implementation from Retinal.ipynb
        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            out_channels=out_channels,
            activation=None,
            decoder_attention_type='scse'  # This is the key difference - SCSE attention
        )

    def forward(self, x):
        return self.model(x)

# -----------------------------
# UNeXt Implementation (from notebook)
# -----------------------------
class DWConv(nn.Module):
    """Depthwise separable convolution"""
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)

    def forward(self, x):
        return self.dwconv(x)


class UNeXtBlock(nn.Module):
    """UNeXt block with depthwise convolution and skip connections"""
    def __init__(self, dim):
        super().__init__()
        self.dwconv = DWConv(dim)
        self.norm = nn.BatchNorm2d(dim)
        self.pwconv1 = nn.Conv2d(dim, dim, 1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        shortcut = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        return x + shortcut


class UNeXt_Custom(nn.Module):
    """UNeXt for segmentation - matches the notebook implementation"""
    def __init__(self, num_classes=1):
        super().__init__()
        dims = [32, 64, 160, 256]

        self.stem = nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(dims[0]),
            nn.GELU()
        )

        self.encoder1 = nn.Sequential(
            nn.Conv2d(dims[0], dims[1], 2, 2),  # Downsample
            UNeXtBlock(dims[1])
        )

        self.encoder2 = nn.Sequential(
            nn.Conv2d(dims[1], dims[2], 2, 2),
            UNeXtBlock(dims[2])
        )

        self.encoder3 = nn.Sequential(
            nn.Conv2d(dims[2], dims[3], 2, 2),
            UNeXtBlock(dims[3])
        )

        self.decoder3 = nn.Sequential(
            nn.ConvTranspose2d(dims[3], dims[2], 2, 2),
            UNeXtBlock(dims[2])
        )

        self.decoder2 = nn.Sequential(
            nn.ConvTranspose2d(dims[2], dims[1], 2, 2),
            UNeXtBlock(dims[1])
        )

        self.decoder1 = nn.Sequential(
            nn.ConvTranspose2d(dims[1], dims[0], 2, 2),
            UNeXtBlock(dims[0])
        )

        self.head = nn.Conv2d(dims[0], num_classes, 1)

    def forward(self, x):
        x = self.stem(x)
        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)

        d3 = self.decoder3(e3) + e2
        d2 = self.decoder2(d3) + e1
        d1 = self.decoder1(d2) + x

        out = self.head(d1)
        return out



# -----------------------------
# DeepLabV3 (torchvision)
# -----------------------------

def build_deeplabv3(in_channels: int = 3, out_channels: int = 1) -> nn.Module:
    if deeplabv3_resnet50 is None:
        raise ImportError("torchvision is required for DeepLabV3 but not properly installed")
    
    model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT)
    # Replace classifiers for binary output
    model.classifier[4] = nn.Conv2d(256, out_channels, kernel_size=1)
    if hasattr(model, 'aux_classifier') and model.aux_classifier is not None:
        model.aux_classifier[4] = nn.Conv2d(256, out_channels, kernel_size=1)
    return model


# -----------------------------
# DeepLabV3+ wrapper (matches user's working implementation)
# -----------------------------
class DeepLabV3Plus_Custom(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 1):
        super().__init__()
        if deeplabv3_resnet50 is None:
            raise ImportError("torchvision is required for DeepLabV3+ but not properly installed")
        
        # Match the exact configuration from user's working code
        # Use pretrained weights (equivalent to pretrained=True in user's code)
        self.model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1)
        # Modify classifier for binary segmentation (1 output channel)
        self.model.classifier[4] = nn.Conv2d(256, out_channels, kernel_size=1)
        # Note: aux_classifier is not modified in the user's code, so we don't modify it either

    def forward(self, x):
        # DeepLabV3 returns a dict with 'out' key - extract the main output as in user's code
        output = self.model(x)
        if isinstance(output, dict) and 'out' in output:
            return output['out']
        return output
    
    def load_state_dict(self, state_dict, strict=True):
        """Load best_deeplabv3_model.pth checkpoint"""
        # The checkpoint was saved with torch.save(model.state_dict(), "best_deeplabv3.pth")
        # So it should be a direct state_dict, not wrapped
        return self.model.load_state_dict(state_dict, strict=strict)


def build_model(name: str, out_channels: int = 1) -> nn.Module:
    if name == "DeepLabV3":
        return build_deeplabv3(3, out_channels)
    if name == "DeepLabV3+" or name == "DeepLabV3Plus":
        # Use torchvision DeepLabV3 to match notebook implementation
        return DeepLabV3Plus_Custom(in_channels=3, out_channels=out_channels)
    if name == "SA_UNet":
        # Use the segmentation_models_pytorch UNet with SCSE attention (matches notebook)
        return SA_UNet_Custom(encoder_name="resnet34", encoder_weights=None, in_channels=3, out_channels=out_channels)
    if name == "R2UNet":
        # Use the user's trained variant with matching layer names
        return R2UNet_Custom(img_ch=3, output_ch=out_channels, t=2)
    if name == "UTNet":
        # Use the exact architecture from the notebook
        return FineTunedUTNet(in_channels=3, out_channels=out_channels)
    if name == "FINE-TUNING UTNET":
        return FineTuningUTNet(in_ch=3, out_ch=out_channels)
    if name == "UNeXt":
        # Use the UNeXt architecture from the notebook
        return UNeXt_Custom(num_classes=out_channels)
    if name == "EnsembleModel1" or name == "Ensemble Model 1":
        # Import here to avoid circular imports
        from .ensemble_models import build_ensemble_model
        return build_ensemble_model(name)
    raise ValueError(f"Unsupported model name: {name}")


def infer_arch_from_filename(fname: str) -> Optional[str]:
    name = fname.lower()
    # Detect ensemble models first
    if "ensemble" in name:
        if "model_1" in name or "1" in name:
            return "EnsembleModel1"
        return "EnsembleModel1"  # Default to Model 1 for now
    # Detect the fine-tuning UTNet FIRST to avoid matching generic 'utnet' below
    if ("fine_utnet" in name) or ("fine-utnet" in name) or ("fineutnet" in name) or ("fine" in name and "utnet" in name):
        return "FINE-TUNING UTNET"
    if "deeplabv3" in name:
        # Check if it's the best model version (DeepLabV3+)
        if "best" in name or "optimized" in name:
            return "DeepLabV3+"
        return "DeepLabV3"
    if "sa-unet" in name or "sa_unet" in name:
        return "SA_UNet"
    if "r2unet" in name:
        return "R2UNet"
    if "unext" in name:
        return "UNeXt"
    if "utnet" in name:
        return "UTNet"
    return None


SUPPORTED_ARCH_NAMES = {"DeepLabV3", "DeepLabV3+", "SA_UNet", "R2UNet", "UTNet", "FINE-TUNING UTNET", "UNeXt", "EnsembleModel1"}


def find_available_models(weights_dir: Path) -> Dict[str, Path]:
    """
    Scan a directory for .pth files and map them to supported model names.
    If multiple files map to the same model name, prefer the most recent by mtime.
    """
    candidates: Dict[str, Tuple[float, Path]] = {}
    for p in weights_dir.glob("*.pth"):
        arch = infer_arch_from_filename(p.name)
        if arch and arch in SUPPORTED_ARCH_NAMES:
            mtime = p.stat().st_mtime
            if arch not in candidates or mtime > candidates[arch][0]:
                candidates[arch] = (mtime, p)
    return {arch: path for arch, (_, path) in candidates.items()}

def _extract_state_dict(checkpoint_obj) -> Optional[Dict[str, torch.Tensor]]:
    """Try common keys to get a state_dict mapping."""
    if isinstance(checkpoint_obj, dict):
        for k in ("model_state_dict", "state_dict", "model", "net", "weights"):
            sd = checkpoint_obj.get(k)
            if isinstance(sd, dict):
                return sd
    # If it looks like a raw state dict
    if isinstance(checkpoint_obj, dict) and all(isinstance(v, torch.Tensor) for v in checkpoint_obj.values()):
        return checkpoint_obj
    return None


def _strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return { (k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items() }


def peek_out_channels(ckpt_path: Path) -> int:
    """
    Load a checkpoint on CPU and try to infer the number of output channels in the final layer.
    Returns 1 if unsure.
    """
    try:
        obj = torch.load(str(ckpt_path), map_location="cpu")
    except Exception:
        return 1

    sd = _extract_state_dict(obj)
    if sd is None:
        return 1
    sd = _strip_module_prefix(sd)

    # Priority keys across common libs
    key_candidates = [
        "classifier.4.weight",               # torchvision DeepLabV3
        "aux_classifier.4.weight",           # aux head
        "segmentation_head.0.weight",        # smp Unet/Unet++
        "Conv_1x1.weight",                   # R2UNet
        "outc.weight",                       # UNet-style
        "final.conv.weight",                 # generic
        "final_conv.weight",                 # FineTunedUTNet
        "final.weight",                      # FineTuningUTNet (transformer variant)
    ]
    for k in key_candidates:
        w = sd.get(k)
        if isinstance(w, torch.Tensor) and w.ndim == 4:
            c_out = int(w.shape[0])
            if 1 <= c_out <= 3:
                return c_out

    # Fallback heuristic: find any 1x1 conv weight and use its out_channels
    for k, w in sd.items():
        if isinstance(w, torch.Tensor) and w.ndim == 4:
            kh, kw = int(w.shape[2]), int(w.shape[3])
            if kh == 1 and kw == 1:
                c_out = int(w.shape[0])
                if 1 <= c_out <= 3:
                    return c_out
    return 1


def load_checkpoint(model: nn.Module, ckpt_path: Path, device: torch.device) -> Tuple[nn.Module, Optional[str]]:
    """
    Load weights into model. Supports either a raw state_dict or a checkpoint dict containing 'model_state_dict'.
    Returns (model, warning_message_if_any).
    """
    warn: Optional[str] = None
    checkpoint = torch.load(str(ckpt_path), map_location=device)
    state_dict = _extract_state_dict(checkpoint) or checkpoint
    if not isinstance(state_dict, dict):
        return model.to(device).eval(), "Checkpoint format not recognized; loaded model with random weights."

    # Strip DataParallel 'module.' prefix if present
    state_dict = _strip_module_prefix(state_dict)

    try:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        msgs = []
        if missing:
            msgs.append(f"missing={len(missing)}")
        if unexpected:
            msgs.append(f"unexpected={len(unexpected)}")
        if msgs:
            warn = f"Loaded with non-strict match ({', '.join(msgs)})."
    except Exception as e:  # pragma: no cover
        warn = f"Failed to load state_dict: {e}"
    model.to(device).eval()
    return model, warn


# -----------------------------
# Helpers: detect and build best-fitting R2UNet variant for a checkpoint
# -----------------------------
def _extract_and_prepare_state_dict(ckpt_path: Path) -> Optional[Dict[str, torch.Tensor]]:
    try:
        obj = torch.load(str(ckpt_path), map_location="cpu")
    except Exception:
        return None
    sd = _extract_state_dict(obj) or (obj if isinstance(obj, dict) else None)
    if not isinstance(sd, dict):
        return None
    return _strip_module_prefix(sd)


def detect_r2unet_variant(ckpt_path: Path) -> str:
    """Return 'original', 'custom', or 'unknown' based on state_dict keys."""
    sd = _extract_and_prepare_state_dict(ckpt_path)
    if not sd:
        return "unknown"
    keys = list(sd.keys())
    has_upconv = any("Up_conv" in k for k in keys)
    has_up_rrcnn = any("Up_RRCNN" in k for k in keys) or any(k.endswith("Up5.weight") or \
                                                           ".Up5." in k for k in keys)
    if has_upconv and not has_up_rrcnn:
        return "original"
    if has_up_rrcnn and not has_upconv:
        return "custom"
    # Tie-breaker: count matches to each variant's expected prefixes
    score_orig = sum(int("Up_conv" in k) for k in keys)
    score_cust = sum(int("Up_RRCNN" in k or ".Up5" in k) for k in keys)
    if score_orig > score_cust:
        return "original"
    if score_cust > score_orig:
        return "custom"
    return "unknown"


def build_r2unet_for_checkpoint(ckpt_path: Path, out_channels: int = 1) -> nn.Module:
    variant = detect_r2unet_variant(ckpt_path)
    if variant == "original":
        # Original implementation in this file (R2UNet)
        return R2UNet(in_channels=3, out_channels=out_channels)
    elif variant == "custom":
        return R2UNet_Custom(img_ch=3, output_ch=out_channels, t=2)
    # Fallback: prefer custom as it matches many community implementations
    return R2UNet_Custom(img_ch=3, output_ch=out_channels, t=2)
