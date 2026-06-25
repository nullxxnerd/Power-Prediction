import os
import sys
import json
import yaml
import random
import logging
import numpy as np
import torch
import pyarrow as pa
import pyarrow.parquet as pq
import matplotlib.pyplot as plt

# Setup logging
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")
logger = logging.getLogger("PredictPowerCharts")

def load_config(config_path: str) -> dict:
    """Loads configuration YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_parquet_subset(
    parquet_path: str,
    mapping_path: str,
    categorical_cols: list,
    numerical_cols: list,
    temporal_cols: list,
    max_len: int = 60,
    num_samples: int = 1000
) -> dict:
    """
    Memory-efficiently loads a small subset of the parquet dataset
    to prevent high RAM usage.
    """
    logger.info(f"Loading a subset of {num_samples} samples from {os.path.basename(parquet_path)}")
    
    # 1. Load mappings and scaling statistics
    if not os.path.exists(mapping_path):
        raise FileNotFoundError(f"Mapping file not found at: {mapping_path}")
    with open(mapping_path, "r", encoding="utf-8") as f:
        map_data = json.load(f)
        mappings = map_data["mappings"]
        stats = map_data["stats"]

    # 2. Open parquet file and read a single RecordBatch
    pf = pq.ParquetFile(parquet_path)
    total_rows = pf.metadata.num_rows
    num_samples = min(num_samples, total_rows)
    
    # Use iter_batches to load exactly num_samples rows without loading the rest of the file
    for batch in pf.iter_batches(batch_size=num_samples):
        table = pa.Table.from_batches([batch])
        break

    # 3. Extract targets and metadata
    sequence_lengths = table.column("sequence_length").to_numpy().astype(np.int32)
    target_consumption_rate = table.column("target_consumption_rate").to_numpy().astype(np.float32)
    target_consumption = table.column("target_consumption").to_numpy().astype(np.float32)
    target_dt = table.column("target_dt").to_numpy().astype(np.float32)
    target_mask = table.column("target_mask").to_numpy().astype(np.uint8)

    # 4. Process static numeric features (scale them using training stats)
    static_nums = np.zeros((num_samples, len(numerical_cols)), dtype=np.float32)
    for idx, col in enumerate(numerical_cols):
        raw_vals = table.column(col).to_numpy().astype(np.float32)
        mean = stats[col]["mean"]
        std = stats[col]["std"]
        static_nums[:, idx] = (raw_vals - mean) / std

    # 5. Process static categorical features (encode them using category maps)
    static_cats = {}
    for col in categorical_cols:
        series = table.column(col).to_pandas().fillna("<missing>").astype(str)
        mapping_dict = mappings[col]
        unknown_idx = mapping_dict["<unknown>"]
        static_cats[col] = series.map(mapping_dict).fillna(unknown_idx).to_numpy(dtype=np.int16)

    # 6. Process temporal features (sequences)
    temporal_data = {}
    if "input_mask" not in temporal_cols:
        temporal_cols = list(temporal_cols) + ["input_mask"]

    for col in temporal_cols:
        temporal_data[col] = np.zeros((num_samples, max_len), dtype=np.float32)
        col_list = table.column(col).to_pandas().tolist()
        for i, seq in enumerate(col_list):
            seq_len = len(seq)
            if seq_len == 0:
                continue
            if seq_len > max_len:
                seq = seq[-max_len:]
                seq_len = max_len
            temporal_data[col][i, :seq_len] = seq

    # Convert to CPU PyTorch Tensors
    sequence_lengths_t = torch.from_numpy(sequence_lengths).long()
    target_consumption_rate_t = torch.from_numpy(target_consumption_rate).float()
    target_consumption_t = torch.from_numpy(target_consumption).float()
    target_dt_t = torch.from_numpy(target_dt).float()
    target_mask_t = torch.from_numpy(target_mask).long()
    
    static_nums_t = torch.from_numpy(static_nums).float()
    static_cats_t = {col: torch.from_numpy(static_cats[col]).long() for col in categorical_cols}
    temporal_data_t = {col: torch.from_numpy(temporal_data[col]).float() for col in temporal_cols}

    return {
        "static_cats": static_cats_t,
        "static_nums": static_nums_t,
        "temporal_feats": temporal_data_t,
        "targets": {
            "target_consumption_rate": target_consumption_rate_t,
            "target_consumption": target_consumption_t,
            "target_dt": target_dt_t,
            "target_mask": target_mask_t
        },
        "sequence_lengths": sequence_lengths_t
    }

def apply_premium_style():
    """Sets a clean, modern, high-quality style config for matplotlib plots."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"]
    plt.rcParams["figure.facecolor"] = "#ffffff"
    plt.rcParams["axes.facecolor"] = "#f8fafc"  # Soft slate gray axes background
    plt.rcParams["axes.edgecolor"] = "#cbd5e1"  # Light gray borders
    plt.rcParams["axes.labelcolor"] = "#334155"  # Dark gray labels
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.color"] = "#e2e8f0"  # Thin gridlines
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.linewidth"] = 0.8
    plt.rcParams["text.color"] = "#0f172a"  # Slate-900 text
    plt.rcParams["xtick.color"] = "#64748b"
    plt.rcParams["ytick.color"] = "#64748b"
    plt.rcParams["xtick.labelsize"] = 9
    plt.rcParams["ytick.labelsize"] = 9

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(script_dir)
    
    from models import get_model, ZINBLoss

    # 1. Load configuration
    config_path = os.path.join(script_dir, "configs/train.yaml")
    config = load_config(config_path)

    # 2. Resolve paths
    checkpoint_path = os.path.abspath(os.path.join(script_dir, config["paths"]["checkpoint_dir"], "best_model.pth"))
    mapping_path = os.path.abspath(os.path.join(script_dir, config["paths"]["mapping_path"]))
    test_path = os.path.abspath(os.path.join(script_dir, config["paths"]["test_sequences"]))

    if not os.path.exists(checkpoint_path):
        logger.error(f"Checkpoint not found at: {checkpoint_path}. Please run training first to generate best_model.pth.")
        sys.exit(1)

    # Apply styling
    apply_premium_style()

    # 3. Load checkpoint and initialize model on appropriate device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Loading checkpoint from: {checkpoint_path} on device: {device}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cat_dims = checkpoint["cat_dims"]

    model = get_model(
        model_type=config["model"]["model_type"],
        cat_dims=cat_dims,
        num_static_features_list=config["features"]["numeric_static"],
        hidden_dim=config["model"]["hidden_dim"],
        time_dim=config["model"]["time_dim"],
        num_layers=config["model"]["num_layers"],
        num_heads=config["model"]["num_heads"],
        dropout=config["model"]["dropout"]
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # 4. Load a subset of 1000 samples memory-efficiently
    data = load_parquet_subset(
        parquet_path=test_path,
        mapping_path=mapping_path,
        categorical_cols=config["features"]["categorical_static"],
        numerical_cols=config["features"]["numeric_static"],
        temporal_cols=config["features"]["temporal"],
        max_len=config["dataset"]["max_input_length"],
        num_samples=1000
    )

    # Filter to only valid targets (target_mask == 1)
    target_mask = data["targets"]["target_mask"]
    valid_indices = torch.where(target_mask == 1)[0]
    if len(valid_indices) == 0:
        logger.error("No valid targets (target_mask == 1) found in the loaded subset.")
        sys.exit(1)

    logger.info(f"Found {len(valid_indices)} valid targets to evaluate.")

    # Slice all data tensors to keep only valid entries
    sequence_lengths = data["sequence_lengths"][valid_indices]
    target_consumption = data["targets"]["target_consumption"][valid_indices]
    target_dt = data["targets"]["target_dt"][valid_indices]
    
    static_nums = data["static_nums"][valid_indices]
    static_cats = {col: t[valid_indices] for col, t in data["static_cats"].items()}
    temporal_feats = {col: t[valid_indices] for col, t in data["temporal_feats"].items()}

    # 5. Run inference
    logger.info("Running model inference on test subset...")
    with torch.no_grad():
        sc_dev = {k: v.to(device) for k, v in static_cats.items()}
        sn_dev = static_nums.to(device)
        tf_dev = {k: v.to(device) for k, v in temporal_feats.items()}
        sl_dev = sequence_lengths.to(device)

        pi_dev, mu_dev, theta_dev = model(sc_dev, sn_dev, tf_dev, sl_dev)
        
        pi = pi_dev.cpu().numpy()
        mu = mu_dev.cpu().numpy()
        theta = theta_dev.cpu().numpy()

    # 6. Evaluate metrics
    target_dt_np = target_dt.numpy()
    target_consumption_np = target_consumption.numpy()
    
    # Expected consumption E[y] = (1 - pi) * mu_cycle = (1 - pi) * mu * target_dt
    predicted_consumption = (1.0 - pi) * mu * target_dt_np
    
    # Calculate MAE and RMSE
    mae = np.mean(np.abs(target_consumption_np - predicted_consumption))
    rmse = np.sqrt(np.mean((target_consumption_np - predicted_consumption) ** 2))
    
    # Calculate correlation (R value)
    if np.std(predicted_consumption) > 0 and np.std(target_consumption_np) > 0:
        r_val = np.corrcoef(target_consumption_np, predicted_consumption)[0, 1]
    else:
        r_val = 0.0

    # Calculate negative log-likelihood on subset
    criterion = ZINBLoss()
    mu_cycle_t = mu_dev * target_dt.to(device)
    loss = criterion(pi_dev, mu_cycle_t, theta_dev, target_consumption.to(device), target_mask[valid_indices].to(device))
    
    logger.info("=========================================")
    logger.info("       INFERENCE METRICS ON SUBSET       ")
    logger.info("=========================================")
    logger.info(f"Subset ZINB NLL Loss:   {loss.item():.4f}")
    logger.info(f"Mean Absolute Error:    {mae:.2f} kWh")
    logger.info(f"Root Mean Squared Error: {rmse:.2f} kWh")
    logger.info(f"Correlation (r):        {r_val:.4f}")
    logger.info("=========================================")

    # 7. Generate prediction forecast charts (4 random users)
    logger.info("Generating prediction forecast charts for random users...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle("Predict-Power: Time-Series Forecast Visualizations", fontsize=16, fontweight="bold", color="#0f172a", y=0.97)

    # Use a fixed seed for selecting the 4 users to keep visual artifacts consistent
    random.seed(123)
    user_idxs = random.sample(range(len(valid_indices)), min(4, len(valid_indices)))

    for i, u_idx in enumerate(user_idxs):
        ax = axes[i // 2, i % 2]
        
        seq_len = sequence_lengths[u_idx].item()
        dts = temporal_feats["input_dt"][u_idx, :seq_len].numpy()
        consumptions = temporal_feats["input_consumption"][u_idx, :seq_len].numpy()
        
        # Reconstruct time axis as cumulative days
        time_days = np.cumsum(dts)
        # Compute daily consumption rate (kWh/day)
        historical_rates = consumptions / (dts + 1e-8)
        
        # Historical sequence plot (solid line with modern slate blue color)
        ax.plot(
            time_days, 
            historical_rates, 
            color="#3b82f6", 
            marker="o", 
            markeredgecolor="#1d4ed8",
            markerfacecolor="#60a5fa",
            markersize=5, 
            linewidth=2.2, 
            label="Historical Cycle Rates"
        )
        
        # Add actual next cycle rate (emerald green star)
        next_dt = target_dt[u_idx].item()
        actual_con = target_consumption[u_idx].item()
        actual_rate = actual_con / next_dt
        target_time = time_days[-1] + next_dt
        
        ax.scatter(
            target_time, 
            actual_rate, 
            color="#10b981", 
            marker="*", 
            s=180, 
            edgecolors="#047857",
            linewidths=1.2,
            label="Actual Next Cycle", 
            zorder=6
        )
        
        # Add predicted next cycle rate (rose red diamond)
        pred_rate = (1.0 - pi[u_idx]) * mu[u_idx]
        
        # Calculate standard deviation/dispersion in daily rate space
        mu_cycle = mu[u_idx] * next_dt
        var_cycle = mu_cycle + (mu_cycle ** 2) / (theta[u_idx] + 1e-8)
        std_rate = np.sqrt(var_cycle) / next_dt
        
        # Draw a beautiful, modern shaded prediction range representing ±1 std dev (rather than error lines)
        lower_bound = max(0.0, pred_rate - std_rate)
        upper_bound = pred_rate + std_rate
        
        # Show range as vertical line + shaded region surrounding forecast time
        ax.vlines(
            target_time, 
            lower_bound, 
            upper_bound, 
            colors="#f43f5e", 
            linestyles="-", 
            linewidths=3.0, 
            alpha=0.35, 
            label="Confidence Interval (±1 SD)"
        )
        
        ax.scatter(
            target_time, 
            pred_rate, 
            color="#e11d48", 
            marker="D", 
            s=90, 
            edgecolors="#9f1239",
            linewidths=1.2,
            label="Predicted Mean Rate", 
            zorder=6
        )
        
        ax.set_title(f"Customer Profile #{u_idx + 1} (History length: {seq_len})", fontsize=12, fontweight="bold", color="#1e293b", pad=10)
        ax.set_xlabel("Elapsed Time (days)", fontsize=10, labelpad=5)
        ax.set_ylabel("Consumption Rate (kWh/day)", fontsize=10, labelpad=5)
        
        # Custom ticks formatting
        ax.tick_params(axis="both", which="both", length=4, width=0.8)
        
        if i == 0:
            ax.legend(loc="upper left", fontsize=9, framealpha=0.9, facecolor="#ffffff", edgecolor="#cbd5e1")

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    forecasts_img_path = os.path.join(script_dir, "prediction_forecasts.png")
    plt.savefig(forecasts_img_path, dpi=180, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved prediction forecast charts to: {forecasts_img_path}")

    # 8. Generate Model Performance Charts (Scatter & Residuals)
    logger.info("Generating model performance scatter and residual plots...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5))
    fig.suptitle("Predict-Power: Comprehensive Model Evaluation", fontsize=16, fontweight="bold", color="#0f172a", y=0.97)

    # Subplot 1: Actual vs Predicted Scatter
    max_val = max(np.max(target_consumption_np), np.max(predicted_consumption))
    
    # Modern scatter with custom alpha and sizing to handle dense regions
    ax1.scatter(
        target_consumption_np, 
        predicted_consumption, 
        color="#4f46e5", 
        alpha=0.35, 
        edgecolors="none", 
        s=20
    )
    
    # Perfect diagonal reference line (crisp crimson dashed)
    ax1.plot([0, max_val], [0, max_val], color="#ef4444", linestyle="--", linewidth=2.2, label="Perfect Forecast Line (y = x)")
    ax1.set_title("Actual vs. Predicted Consumption (kWh)", fontsize=13, fontweight="bold", color="#1e293b", pad=12)
    ax1.set_xlabel("Actual Consumption per billing cycle (kWh)", fontsize=10, labelpad=6)
    ax1.set_ylabel("Predicted Expected Consumption (kWh)", fontsize=10, labelpad=6)
    ax1.set_xlim(0, max_val)
    ax1.set_ylim(0, max_val)
    ax1.legend(loc="upper left", framealpha=0.9, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Subplot 2: Residuals Histogram
    residuals = target_consumption_np - predicted_consumption
    res_std = np.std(residuals)
    res_mean = np.mean(residuals)
    
    # Draw soft-colored histogram for residuals
    ax2.hist(
        residuals, 
        bins=60, 
        range=(res_mean - 3.5*res_std, res_mean + 3.5*res_std), 
        color="#38bdf8", 
        edgecolor="#0284c7", 
        linewidth=0.8,
        alpha=0.8
    )
    
    # Zero-line to see skewness
    ax2.axvline(0, color="#ef4444", linestyle="-", linewidth=1.5, alpha=0.8)
    ax2.set_title("Distribution of Forecast Residuals (Errors)", fontsize=13, fontweight="bold", color="#1e293b", pad=12)
    ax2.set_xlabel("Residual (Actual - Predicted, kWh)", fontsize=10, labelpad=6)
    ax2.set_ylabel("Frequency", fontsize=10, labelpad=6)

    # Premium metrics display box
    metrics_text = (
        f"TEST SUBSET METRICS\n"
        f"-------------------\n"
        f"ZINB Loss: {loss.item():.4f}\n"
        f"MAE:       {mae:.2f} kWh\n"
        f"RMSE:      {rmse:.2f} kWh\n"
        f"Corr (r):  {r_val:.4f}"
    )
    props = dict(boxstyle="round,pad=0.8", facecolor="#ffffff", alpha=0.95, edgecolor="#e2e8f0", linewidth=1.2)
    ax2.text(
        0.05, 0.95, 
        metrics_text, 
        transform=ax2.transAxes, 
        fontsize=10, 
        fontfamily="monospace",
        color="#334155",
        verticalalignment="top", 
        bbox=props
    )

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    performance_img_path = os.path.join(script_dir, "model_performance.png")
    plt.savefig(performance_img_path, dpi=180, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved model performance analysis charts to: {performance_img_path}")
    logger.info("Prediction chart generation completed successfully!")

if __name__ == "__main__":
    main()
