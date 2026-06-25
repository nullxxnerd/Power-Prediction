import torch
import torch.nn as nn

class ZINBLoss(nn.Module):
    """
    Zero-Inflated Negative Binomial (ZINB) Negative Log-Likelihood Loss.
    Stably computes the negative log likelihood of a ZINB distribution given the parameters:
    - pi: Zero inflation probability (probability of exactly 0 usage)
    - mu: Mean rate when active
    - theta: Dispersion parameter (variance control)
    - y: Actual target consumption value
    - mask: Optional binary mask (0 = padded/missing, 1 = valid)
    """
    def __init__(self, eps: float = 1e-7):
        super().__init__()
        self.eps = eps

    def forward(
        self,
        pi: torch.Tensor,
        mu: torch.Tensor,
        theta: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor = None
    ) -> torch.Tensor:
        # Clamp inputs for numerical stability to avoid log(0) or division-by-zero
        pi = torch.clamp(pi, self.eps, 1.0 - self.eps)
        mu = torch.clamp(mu, min=self.eps, max=1e5)
        theta = torch.clamp(theta, min=self.eps, max=1e5)

        # Log Gamma terms and intermediate log values for the Negative Binomial PMF
        log_theta = torch.log(theta)
        log_mu_theta = torch.log(mu + theta)
        
        # Clamp targets to be at least 1.0 for positive branch to avoid log(0) or NaNs in gradients.
        y_pos = torch.where(y > 0, y, torch.ones_like(y))
        
        # Log probability under Negative Binomial: log P_NB(y) for y > 0
        log_nb_pos = (
            torch.lgamma(y_pos + theta) 
            - torch.lgamma(y_pos + 1.0) 
            - torch.lgamma(theta) 
            + theta * (log_theta - log_mu_theta) 
            + y_pos * (torch.log(mu) - log_mu_theta)
        )
        
        # Log probability under Negative Binomial: log P_NB(0) for y == 0
        log_nb_zero = theta * (log_theta - log_mu_theta)
        
        # Log probability under ZINB:
        log_pi = torch.log(pi)
        log_one_minus_pi = torch.log(1.0 - pi)
        
        # For y == 0: log P_ZINB(0) = log(pi + (1 - pi) * P_NB(0))
        log_zinb_zero = torch.logaddexp(log_pi, log_one_minus_pi + log_nb_zero)
        
        # For y > 0: log P_ZINB(y) = log(1 - pi) + log P_NB(y)
        log_zinb_positive = log_one_minus_pi + log_nb_pos
        
        # Combine zero and positive components stably using torch.where
        loss = torch.where(y > 0, -log_zinb_positive, -log_zinb_zero)
        
        # Apply mask if provided
        if mask is not None:
            loss = loss * mask.float()
            # Average loss over valid elements only
            return loss.sum() / (mask.float().sum() + self.eps)
        else:
            return loss.mean()
