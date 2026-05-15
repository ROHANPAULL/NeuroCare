"""
Attention U-Net 3D
U-Net with attention gates at skip connections
"""
import torch
import torch.nn as nn


class ConvBlock3D(nn.Module):
    """Double convolution block"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)


class AttentionGate3D(nn.Module):
    """
    Attention Gate for 3D U-Net
    Focuses on relevant features from skip connections
    """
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
        """
        gate: from decoder (lower resolution)
        skip: from encoder (higher resolution)
        """
        # Upsample gate to match skip size
        g = self.W_g(gate)
        
        # Downsample or match skip
        x = self.W_x(skip)
        
        # Match sizes if needed
        if g.shape[2:] != x.shape[2:]:
            g = nn.functional.interpolate(g, size=x.shape[2:], mode='trilinear', align_corners=True)
        
        # Attention
        psi = self.relu(g + x)
        psi = self.psi(psi)
        
        return skip * psi


class Encoder3D(nn.Module):
    """Encoder block"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = ConvBlock3D(in_channels, out_channels)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
    
    def forward(self, x):
        conv_out = self.conv(x)
        pool_out = self.pool(conv_out)
        return conv_out, pool_out


class AttentionDecoder3D(nn.Module):
    """Decoder block with attention gate"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.attention = AttentionGate3D(
            gate_channels=in_channels // 2,
            skip_channels=in_channels // 2,
            inter_channels=in_channels // 4
        )
        self.conv = ConvBlock3D(in_channels, out_channels)
    
    def forward(self, x, skip):
        x = self.up(x)
        
        # Handle size mismatch
        if x.shape != skip.shape:
            x = self._pad_to_match(x, skip)
        
        # Apply attention to skip connection
        skip = self.attention(x, skip)
        
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)
    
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


class AttentionUNet3D(nn.Module):
    """
    Attention U-Net 3D
    
    Key difference from vanilla U-Net:
    - Attention gates at skip connections
    - Helps focus on relevant tumor regions
    """
    def __init__(self, in_channels=4, num_classes=4, base_filters=32):
        super().__init__()
        
        f = base_filters
        
        # Encoder
        self.enc1 = Encoder3D(in_channels, f)
        self.enc2 = Encoder3D(f, f*2)
        self.enc3 = Encoder3D(f*2, f*4)
        self.enc4 = Encoder3D(f*4, f*8)
        
        # Bottleneck
        self.bottleneck = ConvBlock3D(f*8, f*16)
        
        # Decoder with attention
        self.dec4 = AttentionDecoder3D(f*16, f*8)
        self.dec3 = AttentionDecoder3D(f*8, f*4)
        self.dec2 = AttentionDecoder3D(f*4, f*2)
        self.dec1 = AttentionDecoder3D(f*2, f)
        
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
        
        # Decoder with attention
        x = self.dec4(x, skip4)
        x = self.dec3(x, skip3)
        x = self.dec2(x, skip2)
        x = self.dec1(x, skip1)
        
        return self.out_conv(x)


if __name__ == "__main__":
    model = AttentionUNet3D(in_channels=4, num_classes=4)
    x = torch.randn(1, 4, 96, 96, 96)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
