"""
Training script for 3D U-Net models
- Trains all 4 models
- Saves checkpoints
- Logs metrics
- Generates plots after each model
"""
import os
import sys
import json
import time
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.amp import GradScaler, autocast

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    DEVICE, CHECKPOINT_DIR, PLOTS_DIR, NUM_EPOCHS,
    LEARNING_RATE, WEIGHT_DECAY, USE_MIXED_PRECISION,
    IN_CHANNELS, NUM_CLASSES, BASE_FILTERS, MODEL_NAMES
)
from src.data_processing import get_dataloaders
from src.models import UNet3D, AttentionUNet3D, ResidualUNet3D, HybridUNet3D
from src.losses import CombinedLoss
from src.metrics import dice_score, MetricTracker
from src.visualization import (
    plot_training_curves, plot_dice_comparison,
    plot_boxplot_metrics, save_results_table, save_model_summary,
    plot_single_model_curves
)


def get_model(model_name):
    """Get model by name"""
    models = {
        "unet3d": UNet3D,
        "attention_unet3d": AttentionUNet3D,
        "residual_unet3d": ResidualUNet3D,
        "hybrid_unet3d": HybridUNet3D
    }
    return models[model_name](
        in_channels=IN_CHANNELS,
        num_classes=NUM_CLASSES,
        base_filters=BASE_FILTERS
    )


def train_epoch(model, loader, criterion, optimizer, scaler, device):
    """Train for one epoch"""
    model.train()
    tracker = MetricTracker()
    
    pbar = tqdm(loader, desc="Training")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        if USE_MIXED_PRECISION:
            with autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        # Track metrics
        with torch.no_grad():
            tracker.update(outputs, labels, loss.item())
        
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
    
    return tracker.get_average()


def validate(model, loader, criterion, device):
    """Validate model"""
    model.eval()
    tracker = MetricTracker()
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Validation"):
            images = images.to(device)
            labels = labels.to(device)
            
            if USE_MIXED_PRECISION:
                with autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            tracker.update(outputs, labels, loss.item())
    
    return tracker.get_average()


def load_existing_history(model_name):
    """Load training history from existing checkpoint"""
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{model_name}_final.pth")
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if "history" in checkpoint:
            return checkpoint["history"], checkpoint.get("best_dice", 0)
    
    # Try best checkpoint
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{model_name}_best.pth")
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if "history" in checkpoint:
            return checkpoint["history"], checkpoint.get("val_dice", {}).get("mean", 0)
    
    return None, 0


def is_model_trained(model_name):
    """Check if model has been fully trained"""
    final_path = os.path.join(CHECKPOINT_DIR, f"{model_name}_final.pth")
    best_path = os.path.join(CHECKPOINT_DIR, f"{model_name}_best.pth")
    
    if os.path.exists(final_path):
        checkpoint = torch.load(final_path, map_location="cpu")
        if "history" in checkpoint and len(checkpoint["history"].get("train_loss", [])) >= NUM_EPOCHS:
            return True
    
    # Check if best checkpoint has enough epochs
    if os.path.exists(best_path):
        checkpoint = torch.load(best_path, map_location="cpu")
        if "history" in checkpoint and len(checkpoint["history"].get("train_loss", [])) >= NUM_EPOCHS:
            return True
    
    return False


def train_model(model_name, train_loader, val_loader, num_epochs=NUM_EPOCHS, 
                callback=None):
    """Train a single model"""
    print(f"\n{'='*50}")
    print(f"Training {model_name}")
    print(f"{'='*50}")
    
    # Initialize
    model = get_model(model_name).to(DEVICE)
    criterion = CombinedLoss(num_classes=NUM_CLASSES)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    
    # Learning rate scheduler
    if model_name == "hybrid_unet3d":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    
    scaler = GradScaler() if USE_MIXED_PRECISION else None
    
    # Training history
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_dice": [],
        "val_dice": [],
        "val_dice_wt": [],
        "val_dice_tc": [],
        "val_dice_et": []
    }
    
    best_dice = 0
    best_epoch = 0
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        # Train
        train_dice, train_iou, train_loss = train_epoch(
            model, train_loader, criterion, optimizer, scaler, DEVICE
        )
        
        # Validate
        val_dice, val_iou, val_loss = validate(model, val_loader, criterion, DEVICE)
        
        # Update scheduler
        scheduler.step()
        
        # Log
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_dice"].append(train_dice["mean"])
        history["val_dice"].append(val_dice["mean"])
        history["val_dice_wt"].append(val_dice.get("whole_tumor", 0))
        history["val_dice_tc"].append(val_dice.get("tumor_core", 0))
        history["val_dice_et"].append(val_dice.get("enhancing_tumor", 0))
        
        print(f"Train Loss: {train_loss:.4f}, Train Dice: {train_dice['mean']:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Dice: {val_dice['mean']:.4f}")
        print(f"Val WT: {val_dice.get('whole_tumor', 0):.4f}, "
              f"TC: {val_dice.get('tumor_core', 0):.4f}, "
              f"ET: {val_dice.get('enhancing_tumor', 0):.4f}")
        
        # Callback for web UI
        if callback:
            callback(epoch + 1, train_loss, val_loss, val_dice["mean"])
        
        # Save best model
        if val_dice["mean"] > best_dice:
            best_dice = val_dice["mean"]
            best_epoch = epoch + 1
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_dice": val_dice,
                "history": history
            }, os.path.join(CHECKPOINT_DIR, f"{model_name}_best.pth"))
            print(f"Saved best model (Dice: {best_dice:.4f})")
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history
            }, os.path.join(CHECKPOINT_DIR, f"{model_name}_epoch{epoch+1}.pth"))
    
    # Save final model
    torch.save({
        "epoch": num_epochs - 1,
        "model_state_dict": model.state_dict(),
        "history": history,
        "best_dice": best_dice,
        "best_epoch": best_epoch
    }, os.path.join(CHECKPOINT_DIR, f"{model_name}_final.pth"))
    
    print(f"\nBest {model_name} Dice: {best_dice:.4f} at epoch {best_epoch}")
    
    return history, best_dice


def generate_model_plots(model_name, history, save_dir):
    """Generate plots for a single model"""
    model_plot_dir = os.path.join(save_dir, model_name)
    os.makedirs(model_plot_dir, exist_ok=True)
    
    # Generate individual model plots
    plot_single_model_curves(history, model_name, model_plot_dir)
    
    # Save model summary
    model = get_model(model_name)
    save_model_summary(model, model_name, model_plot_dir)
    
    print(f"Plots saved to {model_plot_dir}")


def train_all_models(num_epochs=NUM_EPOCHS, callback=None):
    """Train all 4 models and generate comparison plots"""
    
    # Create directories
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    
    # Get data
    print("Loading data...")
    train_loader, val_loader = get_dataloaders()
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Train each model
    all_histories = {}
    all_best_dice = {}
    
    for model_name in MODEL_NAMES:
        # Check if already trained
        if is_model_trained(model_name):
            print(f"\n{'='*50}")
            print(f"Skipping {model_name} - already trained")
            print(f"{'='*50}")
            history, best_dice = load_existing_history(model_name)
            if history:
                all_histories[model_name] = history
                all_best_dice[model_name] = best_dice
                # Generate plots for this model
                generate_model_plots(model_name, history, PLOTS_DIR)
            continue
        
        # Train model
        history, best_dice = train_model(
            model_name, train_loader, val_loader, num_epochs, callback
        )
        all_histories[model_name] = history
        all_best_dice[model_name] = best_dice
        
        # Generate plots for this model immediately after training
        generate_model_plots(model_name, history, PLOTS_DIR)
    
    # Generate comparison plots (only if we have multiple models)
    if len(all_histories) > 1:
        print("\nGenerating comparison plots...")
        plot_training_curves(all_histories, PLOTS_DIR)
        plot_dice_comparison(all_best_dice, PLOTS_DIR)
        
        # Collect final metrics for boxplot
        final_metrics = collect_final_metrics(val_loader)
        if any(final_metrics[m]["wt"] for m in final_metrics):
            plot_boxplot_metrics(final_metrics, PLOTS_DIR)
        
        # Save results table
        save_results_table(all_histories, all_best_dice, PLOTS_DIR)
    
    print("\nTraining complete! Results saved to plots/")
    
    return all_histories, all_best_dice


def collect_final_metrics(val_loader):
    """Collect metrics from all trained models for boxplot"""
    metrics = {name: {"wt": [], "tc": [], "et": []} for name in MODEL_NAMES}
    
    for model_name in MODEL_NAMES:
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{model_name}_best.pth")
        if not os.path.exists(checkpoint_path):
            continue
        
        model = get_model(model_name).to(DEVICE)
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)
                
                if USE_MIXED_PRECISION:
                    with autocast('cuda'):
                        outputs = model(images)
                else:
                    outputs = model(images)
                
                dice = dice_score(outputs, labels)
                metrics[model_name]["wt"].append(dice.get("whole_tumor", 0))
                metrics[model_name]["tc"].append(dice.get("tumor_core", 0))
                metrics[model_name]["et"].append(dice.get("enhancing_tumor", 0))
    
    return metrics


if __name__ == "__main__":
    train_all_models()
