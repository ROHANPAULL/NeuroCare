"""
Data processing for BraTS dataset
- Load NIfTI files
- Preprocessing (normalization, cropping)
- Augmentation
- PyTorch Dataset
"""
import os
import json
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import random

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, PATCH_SIZE, SEED, VAL_SPLIT, BATCH_SIZE, NUM_WORKERS


class BraTSDataset(Dataset):
    """BraTS 2020 Dataset for 3D brain tumor segmentation"""
    
    def __init__(self, data_list, transform=None, patch_size=PATCH_SIZE):
        self.data_list = data_list
        self.transform = transform
        self.patch_size = patch_size
    
    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, idx):
        item = self.data_list[idx]
        
        # Load image (4 modalities stacked)
        image_path = os.path.join(DATA_DIR, item["image"].replace("./", ""))
        label_path = os.path.join(DATA_DIR, item["label"].replace("./", ""))
        
        # Load NIfTI
        image = nib.load(image_path).get_fdata().astype(np.float32)
        label = nib.load(label_path).get_fdata().astype(np.int64)
        
        # image shape: (H, W, D, 4) -> (4, H, W, D)
        image = np.transpose(image, (3, 0, 1, 2))
        
        # Normalize each modality (z-score)
        for i in range(image.shape[0]):
            mask = image[i] > 0
            if mask.sum() > 0:
                mean = image[i][mask].mean()
                std = image[i][mask].std()
                if std > 0:
                    image[i] = (image[i] - mean) / std
                image[i][~mask] = 0
        
        # Random crop to patch size
        image, label = self._random_crop(image, label)
        
        # Apply augmentations
        if self.transform:
            image, label = self.transform(image, label)
        
        # Convert to tensors
        image = torch.from_numpy(image.copy())
        label = torch.from_numpy(label.copy())
        
        return image, label
    
    def _random_crop(self, image, label):
        """Random crop to patch size"""
        _, h, w, d = image.shape
        ph, pw, pd = self.patch_size
        
        # Ensure we don't go out of bounds
        h_start = random.randint(0, max(0, h - ph))
        w_start = random.randint(0, max(0, w - pw))
        d_start = random.randint(0, max(0, d - pd))
        
        image = image[:, h_start:h_start+ph, w_start:w_start+pw, d_start:d_start+pd]
        label = label[h_start:h_start+ph, w_start:w_start+pw, d_start:d_start+pd]
        
        # Pad if necessary
        image = self._pad_if_needed(image, self.patch_size)
        label = self._pad_label_if_needed(label, self.patch_size)
        
        return image, label
    
    def _pad_if_needed(self, image, target_size):
        """Pad image to target size"""
        _, h, w, d = image.shape
        th, tw, td = target_size
        
        pad_h = max(0, th - h)
        pad_w = max(0, tw - w)
        pad_d = max(0, td - d)
        
        if pad_h > 0 or pad_w > 0 or pad_d > 0:
            image = np.pad(image, ((0, 0), (0, pad_h), (0, pad_w), (0, pad_d)), mode='constant')
        
        return image
    
    def _pad_label_if_needed(self, label, target_size):
        """Pad label to target size"""
        h, w, d = label.shape
        th, tw, td = target_size
        
        pad_h = max(0, th - h)
        pad_w = max(0, tw - w)
        pad_d = max(0, td - d)
        
        if pad_h > 0 or pad_w > 0 or pad_d > 0:
            label = np.pad(label, ((0, pad_h), (0, pad_w), (0, pad_d)), mode='constant')
        
        return label


def augment_3d(image, label):
    """3D augmentations for training"""
    # Random flip along each axis
    if random.random() > 0.5:
        image = np.flip(image, axis=1).copy()
        label = np.flip(label, axis=0).copy()
    if random.random() > 0.5:
        image = np.flip(image, axis=2).copy()
        label = np.flip(label, axis=1).copy()
    if random.random() > 0.5:
        image = np.flip(image, axis=3).copy()
        label = np.flip(label, axis=2).copy()
    
    # Random intensity shift
    if random.random() > 0.5:
        shift = random.uniform(-0.1, 0.1)
        scale = random.uniform(0.9, 1.1)
        image = image * scale + shift
    
    return image, label


def load_dataset_json():
    """Load dataset.json and return train/val splits"""
    json_path = os.path.join(DATA_DIR, "dataset.json")
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    training_data = data["training"]
    
    # Split into train/val
    train_data, val_data = train_test_split(
        training_data, 
        test_size=VAL_SPLIT, 
        random_state=SEED
    )
    
    return train_data, val_data


def get_dataloaders():
    """Get train and validation dataloaders"""
    train_data, val_data = load_dataset_json()
    
    train_dataset = BraTSDataset(train_data, transform=augment_3d)
    val_dataset = BraTSDataset(val_data, transform=None)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Test data loading
    train_loader, val_loader = get_dataloaders()
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Test one batch
    for images, labels in train_loader:
        print(f"Image shape: {images.shape}")
        print(f"Label shape: {labels.shape}")
        print(f"Label unique values: {torch.unique(labels)}")
        break
