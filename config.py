
import os
import torch

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "Task01_BrainTumour")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

# Data settings
PATCH_SIZE = (96, 96, 96)  # Optimized for 6GB VRAM
NUM_CLASSES = 4  # background, edema, non-enhancing, enhancing
IN_CHANNELS = 4  # FLAIR, T1w, T1gd, T2w

# Training settings
BATCH_SIZE = 2  # Trying 2 - if OOM, change back to 1
NUM_WORKERS = 6
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
NUM_EPOCHS = 100
VAL_SPLIT = 0.2

# Model settings
BASE_FILTERS = 32  # Starting filters (32->64->128->256)
USE_MIXED_PRECISION = True  # FP16 to save memory

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model names for training
MODEL_NAMES = ["unet3d", "attention_unet3d", "residual_unet3d", "hybrid_unet3d"]

# Seed for reproducibility
SEED = 42
