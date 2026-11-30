"""Shared environment, GPU configuration, and reproducibility utilities."""

import json
import os
import random
from pathlib import Path
import numpy as np
import tensorflow as tf


def load_config(config_path: str | Path = "configs/project_config.json") -> dict:
    """Load the project JSON configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def set_global_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def configure_gpu(verbose: bool = True) -> list:
    """Enable TensorFlow GPU memory growth safely; handle no-GPU gracefully."""
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        if verbose:
            print("[GPU] No GPU detected by TensorFlow; running on CPU.")
        return []

    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as exc:
            # Memory growth must be set before GPUs are initialized.
            if verbose:
                print(f"[GPU] Could not set memory growth on {gpu.name}: {exc}")
    if verbose:
        print(f"[GPU] Configured memory growth for {len(gpus)} GPU(s): {[g.name for g in gpus]}")
    return gpus


def get_gpu_memory_info() -> dict | None:
    """Return current and peak GPU memory usage in MiB if GPU is available."""
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        return None
    try:
        info = tf.config.experimental.get_memory_info("GPU:0")
        return {
            "current_mib": round(info["current"] / (1024 ** 2), 2),
            "peak_mib": round(info["peak"] / (1024 ** 2), 2),
        }
    except Exception:
        return None
