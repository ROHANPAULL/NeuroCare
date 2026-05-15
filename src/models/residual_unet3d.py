"""
Residual U-Net 3D
U-Net with residual connections in conv blocks
"""
import torch
import torch.nn as nn


class ResidualBlock3D(nn.Module):
    """
    Residual convolution block
    Adds skip connection within the block for better gradient flow
    """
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
        
        # Skip connection (1x1 conv if channels change)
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


class ResidualEncoder3D(nn.Module):
    """Encoder with residual blocks"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.res_block = ResidualBlock3D(in_channels, out_channels)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
    
    def forward(self, x):
        conv_out = self.res_block(x)
        pool_out = self.pool(conv_out)
        return conv_out, pool_out


class ResidualDecoder3D(nn.Module):
    """Decoder with residual blocks"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.res_block = ResidualBlock3D(in_channels, out_channels)
    
    def forward(self, x, skip):
        x = self.up(x)
        
        # Handle size mismatch
        if x.shape != skip.shape:
            x = self._pad_to_match(x, skip)
        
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


class ResidualUNet3D(nn.Module):
    """
    Residual U-Net 3D
    
    Key difference from vanilla U-Net:
    - Residual connections in each conv block
    - Better gradient flow for deeper networks
    - Helps with vanishing gradient problem
    """
    def __init__(self, in_channels=4, num_classes=4, base_filters=32):
        super().__init__()
        
        f = base_filters
        
        # Encoder
        self.enc1 = ResidualEncoder3D(in_channels, f)
        self.enc2 = ResidualEncoder3D(f, f*2)
        self.enc3 = ResidualEncoder3D(f*2, f*4)
        self.enc4 = ResidualEncoder3D(f*4, f*8)
        
        # Bottleneck
        self.bottleneck = ResidualBlock3D(f*8, f*16)
        
        # Decoder
        self.dec4 = ResidualDecoder3D(f*16, f*8)
        self.dec3 = ResidualDecoder3D(f*8, f*4)
        self.dec2 = ResidualDecoder3D(f*4, f*2)
        self.dec1 = ResidualDecoder3D(f*2, f)
        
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
        
        # Decoder
        x = self.dec4(x, skip4)
        x = self.dec3(x, skip3)
        x = self.dec2(x, skip2)
        x = self.dec1(x, skip1)
        
        return self.out_conv(x)


if __name__ == "__main__":
    model = ResidualUNet3D(in_channels=4, num_classes=4)
    x = torch.randn(1, 4, 96, 96, 96)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
