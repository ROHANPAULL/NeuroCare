"""
Evaluation metrics for segmentation
- Dice Score (per class and mean)
- IoU (Intersection over Union)
- Hausdorff Distance
"""
import torch
import numpy as np
from scipy.ndimage import distance_transform_edt
import torch.nn.functional as F


def dice_score(pred, target, num_classes=4, smooth=1e-5):
    """
    Calculate Dice score per class
    
    pred: (B, C, D, H, W) - logits or probabilities
    target: (B, D, H, W) - class indices
    
    Returns: dict with dice per class and mean
    """
    # Get predictions
    if pred.dim() == 5:
        pred = torch.argmax(pred, dim=1)  # (B, D, H, W)
    
    dice_scores = {}
    class_names = ["background", "edema", "non_enhancing", "enhancing"]
    
    for c in range(num_classes):
        pred_c = (pred == c).float()
        target_c = (target == c).float()
        
        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()
        
        dice = (2. * intersection + smooth) / (union + smooth)
        dice_scores[class_names[c]] = dice.item()
    
    # Mean dice (excluding background)
    dice_scores["mean"] = np.mean([dice_scores[k] for k in class_names[1:]])
    
    # BraTS specific regions
    # Whole Tumor (WT): labels 1, 2, 3
    # Tumor Core (TC): labels 2, 3
    # Enhancing Tumor (ET): label 3
    
    # Whole Tumor
    pred_wt = ((pred == 1) | (pred == 2) | (pred == 3)).float()
    target_wt = ((target == 1) | (target == 2) | (target == 3)).float()
    dice_scores["whole_tumor"] = dice_coefficient(pred_wt, target_wt, smooth)
    
    # Tumor Core
    pred_tc = ((pred == 2) | (pred == 3)).float()
    target_tc = ((target == 2) | (target == 3)).float()
    dice_scores["tumor_core"] = dice_coefficient(pred_tc, target_tc, smooth)
    
    # Enhancing Tumor
    pred_et = (pred == 3).float()
    target_et = (target == 3).float()
    dice_scores["enhancing_tumor"] = dice_coefficient(pred_et, target_et, smooth)
    
    return dice_scores


def dice_coefficient(pred, target, smooth=1e-5):
    """Calculate dice coefficient for binary masks"""
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    return ((2. * intersection + smooth) / (union + smooth)).item()


def iou_score(pred, target, num_classes=4, smooth=1e-5):
    """
    Calculate IoU (Jaccard) score per class
    """
    if pred.dim() == 5:
        pred = torch.argmax(pred, dim=1)
    
    iou_scores = {}
    class_names = ["background", "edema", "non_enhancing", "enhancing"]
    
    for c in range(num_classes):
        pred_c = (pred == c).float()
        target_c = (target == c).float()
        
        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum() - intersection
        
        iou = (intersection + smooth) / (union + smooth)
        iou_scores[class_names[c]] = iou.item()
    
    iou_scores["mean"] = np.mean([iou_scores[k] for k in class_names[1:]])
    
    return iou_scores


def hausdorff_distance_95(pred, target, num_classes=4):
    """
    Calculate 95th percentile Hausdorff distance
    Only for non-empty predictions
    """
    if pred.dim() == 5:
        pred = torch.argmax(pred, dim=1)
    
    pred = pred.cpu().numpy()
    target = target.cpu().numpy()
    
    hd_scores = {}
    class_names = ["background", "edema", "non_enhancing", "enhancing"]
    
    for c in range(1, num_classes):  # Skip background
        pred_c = (pred == c).astype(np.float32)
        target_c = (target == c).astype(np.float32)
        
        # Skip if either is empty
        if pred_c.sum() == 0 or target_c.sum() == 0:
            hd_scores[class_names[c]] = np.nan
            continue
        
        hd = compute_hausdorff_95(pred_c, target_c)
        hd_scores[class_names[c]] = hd
    
    # Mean HD (excluding NaN)
    valid_hd = [v for v in [hd_scores[k] for k in class_names[1:]] if not np.isnan(v)]
    hd_scores["mean"] = np.mean(valid_hd) if valid_hd else np.nan
    
    return hd_scores


def compute_hausdorff_95(pred, target):
    """Compute 95th percentile Hausdorff distance for a single class"""
    # Distance transform
    pred_dist = distance_transform_edt(1 - pred)
    target_dist = distance_transform_edt(1 - target)
    
    # Surface distances
    pred_surface = pred_dist[target > 0]
    target_surface = target_dist[pred > 0]
    
    if len(pred_surface) == 0 or len(target_surface) == 0:
        return np.nan
    
    # 95th percentile
    hd95 = max(np.percentile(pred_surface, 95), np.percentile(target_surface, 95))
    
    return hd95


class MetricTracker:
    """Track metrics during training"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.dice_scores = []
        self.iou_scores = []
        self.losses = []
    
    def update(self, pred, target, loss=None):
        dice = dice_score(pred, target)
        iou = iou_score(pred, target)
        
        self.dice_scores.append(dice)
        self.iou_scores.append(iou)
        
        if loss is not None:
            self.losses.append(loss)
    
    def get_average(self):
        """Get average metrics"""
        avg_dice = {}
        avg_iou = {}
        
        if not self.dice_scores:
            return {}, {}, 0
        
        # Average each key
        for key in self.dice_scores[0].keys():
            avg_dice[key] = np.mean([d[key] for d in self.dice_scores])
        
        for key in self.iou_scores[0].keys():
            avg_iou[key] = np.mean([d[key] for d in self.iou_scores])
        
        avg_loss = np.mean(self.losses) if self.losses else 0
        
        return avg_dice, avg_iou, avg_loss


if __name__ == "__main__":
    # Test metrics
    pred = torch.randint(0, 4, (2, 32, 32, 32))
    target = torch.randint(0, 4, (2, 32, 32, 32))
    
    dice = dice_score(pred, target)
    iou = iou_score(pred, target)
    
    print("Dice scores:", dice)
    print("IoU scores:", iou)
