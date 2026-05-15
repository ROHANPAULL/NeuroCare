"""
Generate plots from existing checkpoints
Run this to generate plots for already trained models
"""
import os
import sys
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import CHECKPOINT_DIR, PLOTS_DIR, MODEL_NAMES
from src.visualization import plot_single_model_curves, save_model_summary
from src.train import get_model


def generate_plots_for_model(model_name):
    """Generate plots for a single trained model"""
    
    # Try to load from final checkpoint first, then best
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{model_name}_final.pth")
    if not os.path.exists(checkpoint_path):
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{model_name}_best.pth")
    
    if not os.path.exists(checkpoint_path):
        print(f"No checkpoint found for {model_name}")
        return False
    
    print(f"Loading {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    
    if "history" not in checkpoint:
        print(f"No history found in checkpoint for {model_name}")
        return False
    
    history = checkpoint["history"]
    
    # Create model-specific plot directory
    model_plot_dir = os.path.join(PLOTS_DIR, model_name)
    os.makedirs(model_plot_dir, exist_ok=True)
    
    # Generate plots
    plot_single_model_curves(history, model_name, model_plot_dir)
    
    # Save model summary
    model = get_model(model_name)
    save_model_summary(model, model_name, model_plot_dir)
    
    print(f"Plots saved to {model_plot_dir}")
    
    # Print summary
    best_dice = max(history["val_dice"])
    best_epoch = history["val_dice"].index(best_dice) + 1
    print(f"  Best Val Dice: {best_dice:.4f} at epoch {best_epoch}")
    print(f"  Best WT: {max(history['val_dice_wt']):.4f}")
    print(f"  Best TC: {max(history['val_dice_tc']):.4f}")
    print(f"  Best ET: {max(history['val_dice_et']):.4f}")
    
    return True


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    
    print("="*50)
    print("Generating plots from existing checkpoints")
    print("="*50)
    
    for model_name in MODEL_NAMES:
        print(f"\n{model_name}:")
        generate_plots_for_model(model_name)
    
    print("\nDone!")


if __name__ == "__main__":
    main()
