"""
Visualization utilities
- Training curves
- Dice comparison charts
- Boxplots
- Segmentation overlays
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import nibabel as nib

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def plot_training_curves(histories, save_dir):
    """Plot training curves for all models"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    colors = {
        "unet3d": "#1f77b4",
        "attention_unet3d": "#ff7f0e", 
        "residual_unet3d": "#2ca02c",
        "hybrid_unet3d": "#d62728"
    }
    
    labels = {
        "unet3d": "3D U-Net",
        "attention_unet3d": "Attention U-Net",
        "residual_unet3d": "Residual U-Net",
        "hybrid_unet3d": "Hybrid (Ours)"
    }
    
    # Training Loss
    ax = axes[0, 0]
    for name, history in histories.items():
        ax.plot(history["train_loss"], color=colors[name], label=labels[name], linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss")
    ax.legend()
    
    # Validation Loss
    ax = axes[0, 1]
    for name, history in histories.items():
        ax.plot(history["val_loss"], color=colors[name], label=labels[name], linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Validation Loss")
    ax.legend()
    
    # Training Dice
    ax = axes[1, 0]
    for name, history in histories.items():
        ax.plot(history["train_dice"], color=colors[name], label=labels[name], linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dice Score")
    ax.set_title("Training Dice Score")
    ax.legend()
    
    # Validation Dice
    ax = axes[1, 1]
    for name, history in histories.items():
        ax.plot(history["val_dice"], color=colors[name], label=labels[name], linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dice Score")
    ax.set_title("Validation Dice Score")
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Also plot per-region dice for validation
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    regions = ["val_dice_wt", "val_dice_tc", "val_dice_et"]
    titles = ["Whole Tumor (WT)", "Tumor Core (TC)", "Enhancing Tumor (ET)"]
    
    for ax, region, title in zip(axes, regions, titles):
        for name, history in histories.items():
            if region in history:
                ax.plot(history[region], color=colors[name], label=labels[name], linewidth=2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Dice Score")
        ax.set_title(title)
        ax.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "dice_per_region.png"), dpi=150, bbox_inches='tight')
    plt.close()


def plot_dice_comparison(best_dice, save_dir):
    """Bar chart comparing best dice scores"""
    labels = {
        "unet3d": "3D U-Net",
        "attention_unet3d": "Attention\nU-Net",
        "residual_unet3d": "Residual\nU-Net",
        "hybrid_unet3d": "Hybrid\n(Ours)"
    }
    
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    
    names = list(best_dice.keys())
    scores = list(best_dice.values())
    display_names = [labels[n] for n in names]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(display_names, scores, color=colors, edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for bar, score in zip(bars, scores):
        height = bar.get_height()
        ax.annotate(f'{score:.4f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax.set_ylabel("Dice Score", fontsize=12)
    ax.set_title("Best Validation Dice Score Comparison", fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1)
    
    # Highlight hybrid if it's the best
    if max(scores) == best_dice.get("hybrid_unet3d", 0):
        bars[-1].set_edgecolor('gold')
        bars[-1].set_linewidth(3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "dice_comparison.png"), dpi=150, bbox_inches='tight')
    plt.close()


def plot_boxplot_metrics(metrics, save_dir):
    """Boxplot of dice scores per region"""
    labels = {
        "unet3d": "3D U-Net",
        "attention_unet3d": "Attention U-Net",
        "residual_unet3d": "Residual U-Net",
        "hybrid_unet3d": "Hybrid (Ours)"
    }
    
    regions = ["wt", "tc", "et"]
    region_names = ["Whole Tumor", "Tumor Core", "Enhancing Tumor"]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for ax, region, region_name in zip(axes, regions, region_names):
        data = []
        model_labels = []
        
        for model_name in metrics.keys():
            if metrics[model_name][region]:
                data.extend(metrics[model_name][region])
                model_labels.extend([labels[model_name]] * len(metrics[model_name][region]))
        
        if data:
            df = pd.DataFrame({"Model": model_labels, "Dice": data})
            sns.boxplot(x="Model", y="Dice", data=df, ax=ax, palette="husl")
            ax.set_title(region_name, fontsize=12, fontweight='bold')
            ax.set_xlabel("")
            ax.set_ylabel("Dice Score")
            ax.tick_params(axis='x', rotation=15)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "boxplot_metrics.png"), dpi=150, bbox_inches='tight')
    plt.close()


def save_results_table(histories, best_dice, save_dir):
    """Save results as CSV and formatted table image"""
    
    # Create results dataframe
    results = []
    
    labels = {
        "unet3d": "3D U-Net",
        "attention_unet3d": "Attention U-Net",
        "residual_unet3d": "Residual U-Net",
        "hybrid_unet3d": "Hybrid (Ours)"
    }
    
    for name in histories.keys():
        history = histories[name]
        results.append({
            "Model": labels[name],
            "Best Dice": f"{best_dice[name]:.4f}",
            "Final Train Loss": f"{history['train_loss'][-1]:.4f}",
            "Final Val Loss": f"{history['val_loss'][-1]:.4f}",
            "Best WT Dice": f"{max(history['val_dice_wt']):.4f}",
            "Best TC Dice": f"{max(history['val_dice_tc']):.4f}",
            "Best ET Dice": f"{max(history['val_dice_et']):.4f}"
        })
    
    df = pd.DataFrame(results)
    
    # Save CSV
    df.to_csv(os.path.join(save_dir, "results_table.csv"), index=False)
    
    # Create table image
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.axis('off')
    
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc='center',
        loc='center',
        colColours=['#4472C4'] * len(df.columns)
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    # Style header
    for i in range(len(df.columns)):
        table[(0, i)].set_text_props(color='white', fontweight='bold')
    
    # Highlight hybrid row
    for i in range(len(df.columns)):
        table[(4, i)].set_facecolor('#E2EFDA')
    
    plt.title("Model Comparison Results", fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "results_table.png"), dpi=150, bbox_inches='tight')
    plt.close()


def save_model_summary(model, model_name, save_dir):
    """Save model architecture summary"""
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    summary = f"""
{'='*60}
Model: {model_name}
{'='*60}

Total Parameters: {total_params:,}
Trainable Parameters: {trainable_params:,}

Architecture:
{model}

{'='*60}
"""
    
    with open(os.path.join(save_dir, f"{model_name}_summary.txt"), 'w') as f:
        f.write(summary)


def plot_segmentation_sample(image, label, pred, save_path, slice_idx=None):
    """
    Plot segmentation overlay for a single sample
    
    image: (4, D, H, W) - 4 modalities
    label: (D, H, W) - ground truth
    pred: (D, H, W) - prediction
    """
    if slice_idx is None:
        # Find slice with most tumor
        tumor_per_slice = (label > 0).sum(axis=(1, 2))
        slice_idx = tumor_per_slice.argmax()
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    
    modalities = ["FLAIR", "T1w", "T1gd", "T2w"]
    
    # Top row: modalities with ground truth overlay
    for i, (ax, mod) in enumerate(zip(axes[0], modalities)):
        ax.imshow(image[i, slice_idx], cmap='gray')
        ax.imshow(label[slice_idx], cmap='jet', alpha=0.3, vmin=0, vmax=3)
        ax.set_title(f"{mod} + GT")
        ax.axis('off')
    
    # Bottom row: modalities with prediction overlay
    for i, (ax, mod) in enumerate(zip(axes[1], modalities)):
        ax.imshow(image[i, slice_idx], cmap='gray')
        ax.imshow(pred[slice_idx], cmap='jet', alpha=0.3, vmin=0, vmax=3)
        ax.set_title(f"{mod} + Pred")
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def generate_segmentation_samples(model, val_loader, model_name, save_dir, num_samples=5):
    """Generate segmentation visualization samples"""
    import torch
    from config import DEVICE, USE_MIXED_PRECISION
    from torch.cuda.amp import autocast
    
    model.eval()
    samples_dir = os.path.join(save_dir, "segmentation_samples")
    os.makedirs(samples_dir, exist_ok=True)
    
    count = 0
    with torch.no_grad():
        for images, labels in val_loader:
            if count >= num_samples:
                break
            
            images = images.to(DEVICE)
            
            if USE_MIXED_PRECISION:
                with autocast():
                    outputs = model(images)
            else:
                outputs = model(images)
            
            preds = torch.argmax(outputs, dim=1)
            
            # Save each sample in batch
            for i in range(images.shape[0]):
                if count >= num_samples:
                    break
                
                img = images[i].cpu().numpy()
                lbl = labels[i].cpu().numpy()
                pred = preds[i].cpu().numpy()
                
                save_path = os.path.join(samples_dir, f"{model_name}_sample_{count}.png")
                plot_segmentation_sample(img, lbl, pred, save_path)
                count += 1


def plot_single_model_curves(history, model_name, save_dir):
    """Plot training curves for a single model"""
    
    labels = {
        "unet3d": "3D U-Net",
        "attention_unet3d": "Attention U-Net",
        "residual_unet3d": "Residual U-Net",
        "hybrid_unet3d": "Hybrid (Ours)"
    }
    
    display_name = labels.get(model_name, model_name)
    
    # Loss curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    ax = axes[0]
    ax.plot(history["train_loss"], label="Train", color="#1f77b4", linewidth=2)
    ax.plot(history["val_loss"], label="Val", color="#ff7f0e", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"{display_name} - Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax = axes[1]
    ax.plot(history["train_dice"], label="Train", color="#1f77b4", linewidth=2)
    ax.plot(history["val_dice"], label="Val", color="#ff7f0e", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dice Score")
    ax.set_title(f"{display_name} - Dice Score")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "loss_dice_curves.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Per-region dice
    fig, ax = plt.subplots(figsize=(10, 5))
    
    ax.plot(history["val_dice_wt"], label="Whole Tumor (WT)", linewidth=2)
    ax.plot(history["val_dice_tc"], label="Tumor Core (TC)", linewidth=2)
    ax.plot(history["val_dice_et"], label="Enhancing Tumor (ET)", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dice Score")
    ax.set_title(f"{display_name} - Validation Dice per Region")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "dice_per_region.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save metrics summary
    summary = {
        "model": model_name,
        "best_val_dice": max(history["val_dice"]),
        "best_epoch": history["val_dice"].index(max(history["val_dice"])) + 1,
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
        "best_wt": max(history["val_dice_wt"]),
        "best_tc": max(history["val_dice_tc"]),
        "best_et": max(history["val_dice_et"])
    }
    
    with open(os.path.join(save_dir, "metrics_summary.json"), 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Save as CSV too
    df = pd.DataFrame({
        "epoch": range(1, len(history["train_loss"]) + 1),
        "train_loss": history["train_loss"],
        "val_loss": history["val_loss"],
        "train_dice": history["train_dice"],
        "val_dice": history["val_dice"],
        "val_dice_wt": history["val_dice_wt"],
        "val_dice_tc": history["val_dice_tc"],
        "val_dice_et": history["val_dice_et"]
    })
    df.to_csv(os.path.join(save_dir, "training_history.csv"), index=False)


if __name__ == "__main__":
    # Test with dummy data
    histories = {
        "unet3d": {"train_loss": [0.5, 0.4, 0.3], "val_loss": [0.6, 0.5, 0.4],
                   "train_dice": [0.5, 0.6, 0.7], "val_dice": [0.4, 0.5, 0.6],
                   "val_dice_wt": [0.6, 0.7, 0.8], "val_dice_tc": [0.5, 0.6, 0.7],
                   "val_dice_et": [0.4, 0.5, 0.6]},
        "hybrid_unet3d": {"train_loss": [0.4, 0.3, 0.2], "val_loss": [0.5, 0.4, 0.3],
                         "train_dice": [0.6, 0.7, 0.8], "val_dice": [0.5, 0.6, 0.7],
                         "val_dice_wt": [0.7, 0.8, 0.85], "val_dice_tc": [0.6, 0.7, 0.75],
                         "val_dice_et": [0.5, 0.6, 0.65]}
    }
    
    best_dice = {"unet3d": 0.6, "hybrid_unet3d": 0.7}
    
    os.makedirs("plots", exist_ok=True)
    plot_training_curves(histories, "plots")
    plot_dice_comparison(best_dice, "plots")
    print("Test plots saved!")
