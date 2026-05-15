"""
Loss functions for segmentation
- Dice Loss
- Cross Entropy Loss
- Combined Loss
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Soft Dice Loss for multi-class segmentation
    """
    def __init__(self, smooth=1e-5, num_classes=4):
        super().__init__()
        self.smooth = smooth
        self.num_classes = num_classes
    
    def forward(self, pred, target):
        """
        pred: (B, C, D, H, W) - logits
        target: (B, D, H, W) - class indices
        """
        # Softmax to get probabilities
        pred = F.softmax(pred, dim=1)
        
        # One-hot encode target
        target_one_hot = F.one_hot(target, self.num_classes)  # (B, D, H, W, C)
        target_one_hot = target_one_hot.permute(0, 4, 1, 2, 3).float()  # (B, C, D, H, W)
        
        # Calculate dice per class
        dice_scores = []
        for c in range(self.num_classes):
            pred_c = pred[:, c]
            target_c = target_one_hot[:, c]
            
            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()
            
            dice = (2. * intersection + self.smooth) / (union + self.smooth)
            dice_scores.append(dice)
        
        # Average dice (excluding background class 0)
        dice_loss = 1 - torch.stack(dice_scores[1:]).mean()  # Skip background
        
        return dice_loss


class CombinedLoss(nn.Module):
    """
    Combined Dice + Cross Entropy Loss
    """
    def __init__(self, dice_weight=0.5, ce_weight=0.5, num_classes=4):
        super().__init__()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.dice_loss = DiceLoss(num_classes=num_classes)
        self.ce_loss = nn.CrossEntropyLoss()
    
    def forward(self, pred, target):
        dice = self.dice_loss(pred, target)
        ce = self.ce_loss(pred, target)
        return self.dice_weight * dice + self.ce_weight * ce


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance
    """
    def __init__(self, gamma=2.0, alpha=None, num_classes=4):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.num_classes = num_classes
    
    def forward(self, pred, target):
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


if __name__ == "__main__":
    # Test losses
    pred = torch.randn(2, 4, 32, 32, 32)
    target = torch.randint(0, 4, (2, 32, 32, 32))
    
    dice_loss = DiceLoss()
    combined_loss = CombinedLoss()
    
    print(f"Dice Loss: {dice_loss(pred, target):.4f}")
    print(f"Combined Loss: {combined_loss(pred, target):.4f}")
