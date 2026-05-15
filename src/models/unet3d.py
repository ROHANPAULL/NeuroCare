"""
Vanilla 3D U-Net
Baseline model for comparison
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


class Encoder3D(nn.Module):
    """Encoder block with conv + maxpool"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = ConvBlock3D(in_channels, out_channels)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
    
    def forward(self, x):
        conv_out = self.conv(x)
        pool_out = self.pool(conv_out)
        return conv_out, pool_out


class Decoder3D(nn.Module):
    """Decoder block with upconv + concat + conv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = ConvBlock3D(in_channels, out_channels)
    
    def forward(self, x, skip):
        x = self.up(x)
        
        # Handle size mismatch
        if x.shape != skip.shape:
            x = self._pad_to_match(x, skip)
        
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)
    
    def _pad_to_match(self, x, target):
        """Pad x to match target size"""
        diff_d = target.size(2) - x.size(2)
        diff_h = target.size(3) - x.size(3)
        diff_w = target.size(4) - x.size(4)
        
        x = nn.functional.pad(x, [
            diff_w // 2, diff_w - diff_w // 2,
            diff_h // 2, diff_h - diff_h // 2,
            diff_d // 2, diff_d - diff_d // 2
        ])
        return x


class UNet3D(nn.Module):
    """
    Vanilla 3D U-Net
    
    Architecture:
    - 4 encoder blocks (32->64->128->256)
    - Bottleneck (512)
    - 4 decoder blocks (256->128->64->32)
    - Output conv (num_classes)
    """
    def __init__(self, in_channels=4, num_classes=4, base_filters=32):
        super().__init__()
        
        f = base_filters  # 32
        
        # Encoder
        self.enc1 = Encoder3D(in_channels, f)      # 32
        self.enc2 = Encoder3D(f, f*2)              # 64
        self.enc3 = Encoder3D(f*2, f*4)            # 128
        self.enc4 = Encoder3D(f*4, f*8)            # 256
        
        # Bottleneck
        self.bottleneck = ConvBlock3D(f*8, f*16)   # 512
        
        # Decoder
        self.dec4 = Decoder3D(f*16, f*8)           # 256
        self.dec3 = Decoder3D(f*8, f*4)            # 128
        self.dec2 = Decoder3D(f*4, f*2)            # 64
        self.dec1 = Decoder3D(f*2, f)              # 32
        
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
        
        # Output
        return self.out_conv(x)


if __name__ == "__main__":
    # Test model
    model = UNet3D(in_channels=4, num_classes=4)
    x = torch.randn(1, 4, 96, 96, 96)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
