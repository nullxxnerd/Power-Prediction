import torch
import numpy as np
from typing import Dict

def evaluate_predictions(
    pi: torch.Tensor,
    mu: torch.Tensor,
    y_rate: torch.Tensor,
    y_consumption: torch.Tensor,
    target_dt: torch.Tensor,
    mask: torch.Tensor = None
) -> Dict[str, float]:
    """
    Computes evaluation metrics (MAE, RMSE) comparing expected ZINB values
    against ground truth target rates and actual total consumption (kWh).
    Only calculates metrics over valid steps where mask == 1.
    """
    # 1. Expected rate of consumption: E[y_rate] = (1 - pi) * mu
    pred_rate = (1.0 - pi) * mu
    
    # 2. Expected total consumption (kWh): E[y_consumption] = E[y_rate] * target_dt
    pred_consumption = pred_rate * target_dt
    
    # Apply mask if available
    if mask is not None:
        valid_indices = (mask > 0)
        
        # If no valid steps, return default zeros
        if not valid_indices.any():
            return {
                "rate_mae": 0.0,
                "rate_rmse": 0.0,
                "consumption_mae": 0.0,
                "consumption_rmse": 0.0
            }
            
        pred_rate = pred_rate[valid_indices]
        y_rate = y_rate[valid_indices]
        pred_consumption = pred_consumption[valid_indices]
        y_consumption = y_consumption[valid_indices]

    # Convert to CPU/NumPy for metrics computation
    pred_rate_np = pred_rate.detach().cpu().numpy()
    y_rate_np = y_rate.detach().cpu().numpy()
    pred_consumption_np = pred_consumption.detach().cpu().numpy()
    y_consumption_np = y_consumption.detach().cpu().numpy()

    # Rate Metrics (kWh/day)
    rate_mae = np.mean(np.abs(pred_rate_np - y_rate_np))
    rate_rmse = np.sqrt(np.mean((pred_rate_np - y_rate_np) ** 2))

    # Consumption Metrics (total kWh in cycle)
    consumption_mae = np.mean(np.abs(pred_consumption_np - y_consumption_np))
    consumption_rmse = np.sqrt(np.mean((pred_consumption_np - y_consumption_np) ** 2))

    return {
        "rate_mae": float(rate_mae),
        "rate_rmse": float(rate_rmse),
        "consumption_mae": float(consumption_mae),
        "consumption_rmse": float(consumption_rmse)
    }
