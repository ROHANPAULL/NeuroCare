"""
Hybrid Attention-Residual U-Net 3D
Combines attention gates with residual connections
OUR PROPOSED MODEL
"""
import torch
import torch.nn as nn


class ResidualBlock3D(nn.Module):
    """Residual convolution block with skip connection"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels)
        )
        
        self.skip = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_channels)
        ) if in_channels != out_channels else nn.Identity()
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        identity = self.skip(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = out + identity
        return self.relu(out)


class AttentionGate3D(nn.Module):
    """Attention gate for focusing on relevant features"""
    def __init__(self, gate_channels, skip_channels, inter_channels):
        super().__init__()
        
        self.W_g = nn.Sequential(
            nn.Conv3d(gate_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(inter_channels)
        )
        
        self.W_x = nn.Sequential(
            nn.Conv3d(skip_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(inter_channels)
        )
        
        self.psi = nn.Sequential(
            nn.Conv3d(inter_channels, 1, kernel_size=1, bias=False),
            nn.BatchNorm3d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, gate, skip):
        g = self.W_g(gate)
        x = self.W_x(skip)
        
        if g.shape[2:] != x.shape[2:]:
            g = nn.functional.interpolate(g, size=x.shape[2:], mode='trilinear', align_corners=True)
        
        psi = self.relu(g + x)
        psi = self.psi(psi)
        
        return skip * psi


class HybridEncoder3D(nn.Module):
    """Encoder with residual blocks"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.res_block = ResidualBlock3D(in_channels, out_channels)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
    
    def forward(self, x):
        conv_out = self.res_block(x)
        pool_out = self.pool(conv_out)
        return conv_out, pool_out


class HybridDecoder3D(nn.Module):
    """Decoder with attention gate + residual block"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        
        # Attention gate
        self.attention = AttentionGate3D(
            gate_channels=in_channels // 2,
            skip_channels=in_channels // 2,
            inter_channels=in_channels // 4
        )
        
        # Residual block after concatenation
        self.res_block = ResidualBlock3D(in_channels, out_channels)
    
    def forward(self, x, skip):
        x = self.up(x)
        
        # Handle size mismatch
        if x.shape != skip.shape:
            x = self._pad_to_match(x, skip)
        
        # Apply attention to skip connection
        skip = self.attention(x, skip)
        
        # Concatenate and apply residual block
        x = torch.cat([skip, x], dim=1)
        return self.res_block(x)
    
    def _pad_to_match(self, x, target):
        diff_d = target.size(2) - x.size(2)
        diff_h = target.size(3) - x.size(3)
        diff_w = target.size(4) - x.size(4)
        
        x = nn.functional.pad(x, [
            diff_w // 2, diff_w - diff_w // 2,
            diff_h // 2, diff_h - diff_h // 2,
            diff_d // 2, diff_d - diff_d // 2
        ])
        return x


class HybridUNet3D(nn.Module):
    """
    Hybrid Attention-Residual U-Net 3D
    
    PROPOSED MODEL combining:
    1. Residual connections in encoder/decoder blocks
       - Better gradient flow
       - Enables deeper networks
       - Reduces vanishing gradient
    
    2. Attention gates at skip connections
       - Focuses on relevant tumor regions
       - Suppresses irrelevant background
       - Improves boundary delineation
    
    Expected benefits:
    - Better segmentation of small tumors (attention)
    - More stable training (residual)
    - Improved boundary accuracy (both)
    """
    def __init__(self, in_channels=4, num_classes=4, base_filters=32):
        super().__init__()
        
        f = base_filters
        
        # Encoder with residual blocks
        self.enc1 = HybridEncoder3D(in_channels, f)
        self.enc2 = HybridEncoder3D(f, f*2)
        self.enc3 = HybridEncoder3D(f*2, f*4)
        self.enc4 = HybridEncoder3D(f*4, f*8)
        
        # Bottleneck with residual
        self.bottleneck = ResidualBlock3D(f*8, f*16)
        
        # Decoder with attention + residual
        self.dec4 = HybridDecoder3D(f*16, f*8)
        self.dec3 = HybridDecoder3D(f*8, f*4)
        self.dec2 = HybridDecoder3D(f*4, f*2)
        self.dec1 = HybridDecoder3D(f*2, f)
        
        # Output
        self.out_conv = nn.Conv3d(f, num_classes, kernel_size=1)
    
    def forward(self, x):
        # Encoder
        skip1, x = self.enc1(x)
        skip2, x = self.enc2(x)
        skip3, x = self.enc3(x)
        skip4, x = self.enc4(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Decoder with attention + residual
        x = self.dec4(x, skip4)
        x = self.dec3(x, skip3)
        x = self.dec2(x, skip2)
        x = self.dec1(x, skip1)
        
        return self.out_conv(x)


if __name__ == "__main__":
    model = HybridUNet3D(in_channels=4, num_classes=4)
    x = torch.randn(1, 4, 96, 96, 96)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
