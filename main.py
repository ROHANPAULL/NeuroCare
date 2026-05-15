"""
Main Flask application
- Web UI for viewing results and plots
"""
import os
import sys
from flask import Flask, render_template, jsonify, send_from_directory

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import PLOTS_DIR, CHECKPOINT_DIR, MODEL_NAMES

app = Flask(__name__)


@app.route("/")
def index():
    """Main page"""
    return render_template("index.html")


@app.route("/api/plots")
def get_plots():
    """Get list of available plots"""
    plots = []
    
    if os.path.exists(PLOTS_DIR):
        # Main comparison plots
        for f in os.listdir(PLOTS_DIR):
            filepath = os.path.join(PLOTS_DIR, f)
            if os.path.isfile(filepath) and f.endswith(('.png', '.jpg')):
                plots.append({
                    "name": f,
                    "path": f"/plots/{f}",
                    "type": "comparison"
                })
        
        # Model-specific plots
        for model_name in MODEL_NAMES:
            model_dir = os.path.join(PLOTS_DIR, model_name)
            if os.path.exists(model_dir):
                for f in os.listdir(model_dir):
                    if f.endswith(('.png', '.jpg')):
                        plots.append({
                            "name": f"{model_name}/{f}",
                            "path": f"/plots/{model_name}/{f}",
                            "type": "model",
                            "model": model_name
                        })
    
    return jsonify(plots)


@app.route("/plots/<path:filename>")
def serve_plot(filename):
    """Serve plot files"""
    return send_from_directory(PLOTS_DIR, filename)


@app.route("/api/results")
def get_results():
    """Get training results summary"""
    results = {}
    
    # Load results from CSV if exists
    csv_path = os.path.join(PLOTS_DIR, "results_table.csv")
    if os.path.exists(csv_path):
        import pandas as pd
        df = pd.read_csv(csv_path)
        results["table"] = df.to_dict(orient="records")
    
    return jsonify(results)


@app.route("/api/winner")
def get_winner():
    """Get winner model stats"""
    import json
    
    winner_data = {
        "name": None,
        "display_name": None,
        "best_dice": 0,
        "best_wt": 0,
        "best_tc": 0,
        "best_et": 0,
        "improvement": 0
    }
    
    display_names = {
        "unet3d": "3D U-Net",
        "attention_unet3d": "Attention U-Net",
        "residual_unet3d": "Residual U-Net",
        "hybrid_unet3d": "Hybrid U-Net (Ours)"
    }
    
    best_dice = 0
    baseline_dice = 0
    
    for model_name in MODEL_NAMES:
        metrics_path = os.path.join(PLOTS_DIR, model_name, "metrics_summary.json")
        if os.path.exists(metrics_path):
            with open(metrics_path, 'r') as f:
                metrics = json.load(f)
            
            # Track baseline
            if model_name == "unet3d":
                baseline_dice = metrics.get("best_val_dice", 0)
            
            # Check if winner
            if metrics.get("best_val_dice", 0) > best_dice:
                best_dice = metrics["best_val_dice"]
                winner_data["name"] = model_name
                winner_data["display_name"] = display_names.get(model_name, model_name)
                winner_data["best_dice"] = metrics.get("best_val_dice", 0)
                winner_data["best_wt"] = metrics.get("best_wt", 0)
                winner_data["best_tc"] = metrics.get("best_tc", 0)
                winner_data["best_et"] = metrics.get("best_et", 0)
    
    # Calculate improvement over baseline
    if baseline_dice > 0 and best_dice > baseline_dice:
        winner_data["improvement"] = ((best_dice - baseline_dice) / baseline_dice) * 100
    
    return jsonify(winner_data)


@app.route("/api/model_info/<model_name>")
def get_model_info(model_name):
    """Get model architecture info"""
    # Try model-specific folder first
    summary_path = os.path.join(PLOTS_DIR, model_name, f"{model_name}_summary.txt")
    
    if not os.path.exists(summary_path):
        # Try root plots folder
        summary_path = os.path.join(PLOTS_DIR, f"{model_name}_summary.txt")
    
    if os.path.exists(summary_path):
        with open(summary_path, 'r') as f:
            return jsonify({"summary": f.read()})
    
    return jsonify({"error": "Model summary not found"}), 404


if __name__ == "__main__":
    # Create directories
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    
    print("="*50)
    print("3D U-Net Brain Tumor Segmentation - Results Viewer")
    print("="*50)
    print(f"Plots directory: {PLOTS_DIR}")
    print("="*50)
    print("Starting server at http://localhost:5000")
    print("="*50)
    
    app.run(debug=True, host="0.0.0.0", port=5000, threaded=True)
