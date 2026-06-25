import os
import yaml
import argparse
import random
import logging
import time
from contextlib import nullcontext
from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import ParquetDataset, collate_fn
from models import get_model, ZINBLoss
from utils import setup_training_logger

def set_seed(seed: int):
    """Sets random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_config(config_path: str) -> dict:
    """Loads training configuration YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def create_metric_totals(device: torch.device) -> dict:
    """Creates streaming metric accumulators to avoid storing whole-epoch tensors."""
    return {
        "count": torch.zeros((), device=device),
        "rate_abs": torch.zeros((), device=device),
        "rate_sq": torch.zeros((), device=device),
        "consumption_abs": torch.zeros((), device=device),
        "consumption_sq": torch.zeros((), device=device),
    }

@torch.no_grad()
def update_metric_totals(
    totals: dict,
    pi: torch.Tensor,
    mu: torch.Tensor,
    y_rate: torch.Tensor,
    y_consumption: torch.Tensor,
    target_dt: torch.Tensor,
    mask: torch.Tensor
) -> None:
    """Accumulates MAE/RMSE components over valid targets only."""
    valid = mask > 0
    valid_count = valid.sum()
    if valid_count == 0:
        return

    pred_rate = (1.0 - pi.float()) * mu.float()
    pred_consumption = pred_rate * target_dt.float()
    rate_err = pred_rate[valid] - y_rate.float()[valid]
    consumption_err = pred_consumption[valid] - y_consumption.float()[valid]

    totals["count"] += valid_count
    totals["rate_abs"] += rate_err.abs().sum()
    totals["rate_sq"] += rate_err.square().sum()
    totals["consumption_abs"] += consumption_err.abs().sum()
    totals["consumption_sq"] += consumption_err.square().sum()

def finalize_metric_totals(totals: dict) -> dict:
    """Converts streaming metric totals into scalar metric values."""
    count = totals["count"].clamp_min(1.0)
    return {
        "rate_mae": float((totals["rate_abs"] / count).detach().cpu()),
        "rate_rmse": float(torch.sqrt(totals["rate_sq"] / count).detach().cpu()),
        "consumption_mae": float((totals["consumption_abs"] / count).detach().cpu()),
        "consumption_rmse": float(torch.sqrt(totals["consumption_sq"] / count).detach().cpu()),
    }

def move_batch_to_device(batch: dict, device: torch.device) -> Tuple[dict, torch.Tensor, dict, dict, torch.Tensor]:
    """Moves a collated batch to the active training device."""
    non_blocking = device.type == "cuda"
    static_cats = {k: v.to(device, non_blocking=non_blocking) for k, v in batch["static_cats"].items()}
    static_nums = batch["static_nums"].to(device, non_blocking=non_blocking)
    temporal_feats = {k: v.to(device, non_blocking=non_blocking) for k, v in batch["temporal_feats"].items()}
    targets = {k: v.to(device, non_blocking=non_blocking) for k, v in batch["targets"].items()}
    sequence_lengths = batch["sequence_lengths"].to(device, non_blocking=non_blocking)
    return static_cats, static_nums, temporal_feats, targets, sequence_lengths

def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float,
    logger: logging.Logger,
    scaler = None,
    use_amp: bool = False
) -> Tuple[float, dict]:
    """Runs a single training epoch."""
    model.train()
    total_loss = 0.0
    total_samples = 0
    
    metric_totals = create_metric_totals(device)
    amp_context = torch.amp.autocast(device_type=device.type, enabled=use_amp) if device.type == "cuda" else nullcontext()

    from tqdm import tqdm
    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc="  Training", leave=False)
    for batch_idx, batch in pbar:
        static_cats, static_nums, temporal_feats, targets, sequence_lengths = move_batch_to_device(batch, device)
        target_rate = targets["target_consumption_rate"]
        target_con = targets["target_consumption"]
        target_dt = targets["target_dt"]
        target_mask = targets["target_mask"]
        
        # Forward pass
        optimizer.zero_grad(set_to_none=True)
        with amp_context:
            pi, mu, theta = model(static_cats, static_nums, temporal_feats, sequence_lengths)
            # Scale daily rate by target_dt to get expected consumption for this cycle
            mu_cycle = mu * target_dt
            # Compute Zero-Inflated Negative Binomial loss against integer consumption
            loss = criterion(
                pi=pi,
                mu=mu_cycle,
                theta=theta,
                y=target_con,
                mask=target_mask
            )
        
        # Backward and optimizer step
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        
        # Accumulate metrics
        total_loss += loss.item() * static_nums.shape[0]
        total_samples += static_nums.shape[0]
        
        update_metric_totals(metric_totals, pi.detach(), mu.detach(), target_rate, target_con, target_dt, target_mask)

        # Update progress bar
        if (batch_idx + 1) % 10 == 0:
            running_loss = total_loss / total_samples
            pbar.set_postfix({"loss": f"{running_loss:.4f}"})

        if (batch_idx + 1) % 1000 == 0:
            running_loss = total_loss / total_samples
            logger.info(f"  Batch {batch_idx + 1}/{len(dataloader)} - Loss: {running_loss:.4f}")

    epoch_loss = total_loss / total_samples
    metrics = finalize_metric_totals(metric_totals)
    
    return epoch_loss, metrics

@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    limit_batches: int = None
) -> Tuple[float, dict]:
    """Evaluates the model on validation or test sets."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    
    from tqdm import tqdm
    metric_totals = create_metric_totals(device)

    pbar = tqdm(dataloader, desc="  Validating", leave=False)
    for batch_idx, batch in enumerate(pbar):
        if limit_batches is not None and batch_idx >= limit_batches:
            break
        static_cats, static_nums, temporal_feats, targets, sequence_lengths = move_batch_to_device(batch, device)
        target_rate = targets["target_consumption_rate"]
        target_con = targets["target_consumption"]
        target_dt = targets["target_dt"]
        target_mask = targets["target_mask"]
        
        pi, mu, theta = model(static_cats, static_nums, temporal_feats, sequence_lengths)
        mu_cycle = mu * target_dt
        
        loss = criterion(
            pi=pi,
            mu=mu_cycle,
            theta=theta,
            y=target_con,
            mask=target_mask
        )
        
        total_loss += loss.item() * static_nums.shape[0]
        total_samples += static_nums.shape[0]
        
        update_metric_totals(metric_totals, pi, mu, target_rate, target_con, target_dt, target_mask)

    val_loss = total_loss / total_samples
    metrics = finalize_metric_totals(metric_totals)
    
    return val_loss, metrics

def main():
    parser = argparse.ArgumentParser(description="Train user power forecasting model.")
    parser.add_argument(
        "--config", 
        type=str, 
        default="configs/train.yaml", 
        help="Path to training config file"
    )
    parser.add_argument(
        "--model_type", 
        type=str, 
        default=None, 
        help="Override model choice (tfh, gru, transformer)"
    )
    parser.add_argument(
        "--dry_run", 
        action="store_true", 
        help="Runs a rapid single-step verification pass"
    )
    args = parser.parse_args()

    # 1. Load configurations
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, args.config)
    config = load_config(config_path)
    
    # Apply CLI overrides if specified
    if args.model_type:
        config["model"]["model_type"] = args.model_type

    # Paths resolution
    checkpoint_dir = os.path.abspath(os.path.join(script_dir, config["paths"]["checkpoint_dir"]))
    mapping_path = os.path.abspath(os.path.join(script_dir, config["paths"]["mapping_path"]))
    train_path = os.path.abspath(os.path.join(script_dir, config["paths"]["train_sequences"]))
    valid_path = os.path.abspath(os.path.join(script_dir, config["paths"]["valid_sequences"]))
    test_path = os.path.abspath(os.path.join(script_dir, config["paths"]["test_sequences"]))

    # 2. Setup logger
    logger = setup_training_logger(checkpoint_dir)
    logger.info(f"Training Pipeline Initialized | Model: {config['model']['model_type'].upper()} | Config Device: {config['training']['device']}")

    # 3. Seed initialization
    set_seed(config["training"]["seed"])

    # 4. Device auto-detection
    device = torch.device(config["training"]["device"] if torch.cuda.is_available() and config["training"]["device"] == "cuda" else "cpu")
    logger.info(f"Activated training device: {device}")
    
    performance_config = config.get("performance", {})
    use_amp = bool(performance_config.get("amp", True) and device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = bool(performance_config.get("cudnn_benchmark", True))
        torch.set_float32_matmul_precision(performance_config.get("matmul_precision", "high"))
    logger.info(f"Performance settings | AMP: {use_amp} | cuDNN benchmark: {torch.backends.cudnn.benchmark if device.type == 'cuda' else False}")

    # Clean VRAM cache before dataset/model allocation
    import gc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 5. Initialize Datasets
    # 5.1 Train set (builds mapping dicts) - Preloaded on target training device
    train_dataset = ParquetDataset(
        parquet_path=train_path,
        mapping_path=mapping_path,
        categorical_cols=config["features"]["categorical_static"],
        numerical_cols=config["features"]["numeric_static"],
        temporal_cols=config["features"]["temporal"],
        max_len=config["dataset"]["max_input_length"],
        is_train=True,
        device=device
    )
    
    # 5.2 Validation & Test sets (loads mappings built by train) - Kept on CPU to save VRAM
    valid_dataset = ParquetDataset(
        parquet_path=valid_path,
        mapping_path=mapping_path,
        categorical_cols=config["features"]["categorical_static"],
        numerical_cols=config["features"]["numeric_static"],
        temporal_cols=config["features"]["temporal"],
        max_len=config["dataset"]["max_input_length"],
        is_train=False,
        device="cpu"
    )
    test_dataset = ParquetDataset(
        parquet_path=test_path,
        mapping_path=mapping_path,
        categorical_cols=config["features"]["categorical_static"],
        numerical_cols=config["features"]["numeric_static"],
        temporal_cols=config["features"]["temporal"],
        max_len=config["dataset"]["max_input_length"],
        is_train=False,
        device="cpu"
    )

    # 6. Initialize DataLoaders
    batch_size = config["dataset"]["batch_size"]
    num_workers = config["dataset"]["num_workers"]
    
    # If device is CUDA, force num_workers to 0 to prevent CUDA multiprocessing errors
    if device.type == "cuda" and num_workers > 0:
        logger.warning(f"Forced num_workers=0 because dataset is preloaded on CUDA device: {device}")
        num_workers = 0
        
    # If dry_run is selected, use a small batch size for quick completion
    if args.dry_run:
        logger.warning("Dry run activated. Restricting batch size to 32 and running minimal epochs.")
        batch_size = 32
        
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        collate_fn=collate_fn, 
        num_workers=num_workers,
        pin_memory=False
    )
    valid_loader = DataLoader(
        valid_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        collate_fn=collate_fn, 
        num_workers=num_workers,
        pin_memory=False
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        collate_fn=collate_fn, 
        num_workers=num_workers,
        pin_memory=False
    )

    # 7. Model setup
    cat_dims = train_dataset.get_categorical_cardinalities()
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
    model.to(device)
    logger.info(f"Model parameters successfully allocated on {device}")
    
    if bool(performance_config.get("compile_model", False)):
        if hasattr(torch, "compile"):
            logger.info("Compiling model with torch.compile...")
            model = torch.compile(model)
        else:
            logger.warning("torch.compile requested but is unavailable in this PyTorch build.")

    # 8. Setup optimizer, loss, scheduler
    criterion = ZINBLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"]
    )
    
    epochs = config["training"]["epochs"]
    if args.dry_run:
        epochs = 1
        
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # 9. Dry Run Verification
    if args.dry_run:
        logger.info("Executing dry-run forward/backward pass...")
        tiny_batch = next(iter(train_loader))
        
        # Test training loop step
        static_cats, static_nums, temporal_feats, targets, sequence_lengths = move_batch_to_device(tiny_batch, device)
        target_con = targets["target_consumption"]
        target_dt = targets["target_dt"]
        target_mask = targets["target_mask"]
        
        optimizer.zero_grad(set_to_none=True)
        amp_context = torch.amp.autocast(device_type=device.type, enabled=use_amp) if device.type == "cuda" else nullcontext()
        with amp_context:
            pi, mu, theta = model(static_cats, static_nums, temporal_feats, sequence_lengths)
            loss = criterion(pi, mu * target_dt, theta, target_con, target_mask)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        
        logger.info(f"Dry-run forward and backward pass succeeded! Single-step loss: {loss.item():.4f}")
        logger.info("Verifying validation metrics evaluation...")
        val_loss, val_metrics = validate(model, valid_loader, criterion, device, limit_batches=5)
        logger.info(f"Dry-run validation succeeded! Val Loss: {val_loss:.4f}, MAE Rate: {val_metrics['rate_mae']:.4f}")
        logger.info("Dry run check passed successfully.")
        return

    # 10. Training Loop execution
    best_val_loss = float("inf")
    checkpoint_path = os.path.join(checkpoint_dir, "best_model.pth")
    
    logger.info(f"Starting model training for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        logger.info(f"\n--- Epoch {epoch}/{epochs} ---")
        epoch_start = time.time()
        
        train_loss, train_metrics = train_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            grad_clip=config["training"]["grad_clip"],
            logger=logger,
            scaler=scaler,
            use_amp=use_amp
        )
        
        val_loss, val_metrics = validate(
            model=model,
            dataloader=valid_loader,
            criterion=criterion,
            device=device
        )
        
        scheduler.step()
        epoch_duration = time.time() - epoch_start
        
        logger.info(
            f"Epoch {epoch}/{epochs} ({epoch_duration:.1f}s) | "
            f"Train Loss: {train_loss:.4f}, MAE: {train_metrics['consumption_mae']:.1f} kWh | "
            f"Val Loss: {val_loss:.4f}, MAE: {val_metrics['consumption_mae']:.1f} kWh"
        )
        
        # Save best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "cat_dims": cat_dims
                },
                checkpoint_path
            )
            logger.info(f"  => Saved new best model checkpoint to {checkpoint_path}")

    # 11. Final evaluation on Test Split
    logger.info("\n============================================================")
    logger.info("Training completed. Evaluating best model on test dataset...")
    logger.info(f"Loading best model checkpoint from {checkpoint_path}...")
    
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint["model_state_dict"])
    
    test_loss, test_metrics = validate(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device
    )
    
    logger.info("============================================================")
    logger.info("                    FINAL TEST RESULTS                      ")
    logger.info("============================================================")
    logger.info(f"Test ZINB NLL Loss: {test_loss:.4f}")
    logger.info(f"Test MAE Rate: {test_metrics['rate_mae']:.4f} kWh/day")
    logger.info(f"Test RMSE Rate: {test_metrics['rate_rmse']:.4f} kWh/day")
    logger.info(f"Test MAE Consumption: {test_metrics['consumption_mae']:.2f} kWh")
    logger.info(f"Test RMSE Consumption: {test_metrics['consumption_rmse']:.2f} kWh")
    logger.info("============================================================")

if __name__ == "__main__":
    main()
