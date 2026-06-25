import os
import logging

def setup_training_logger(log_dir: str) -> logging.Logger:
    """
    Sets up file and console loggers for the training pipeline.
    """
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "training.log")

    logger = logging.getLogger("PredictPower")
    logger.setLevel(logging.INFO)

    # Prevent duplicating handlers if already initialized
    if not logger.handlers:
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )

        # File Handler
        fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

        # Console Stream Handler
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)

    logger.info(f"Training logger initialized. Logs saved to: {log_file}")
    return logger
