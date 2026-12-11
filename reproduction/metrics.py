"""Position errors as aggregated in Tables S1, S3 and S4."""

import numpy as np


def trajectory_errors(predicted, target):
    """Inputs are inverse-scaled windows in longitude, latitude, height, speed order."""
    target = target[..., :2]
    error = predicted[..., :2] - target
    squared = np.square(error)
    valid = (target != 0).all(axis=(1, 2))
    # Compute RMSE across windows first, then average over steps and coordinates.
    return {
        "mse": squared.mean(),
        "mape": 100 * np.abs(error[valid] / target[valid]).mean() if valid.any() else np.nan,
        "rmse": np.sqrt(squared.mean(axis=0)).mean(),
        "mae": np.abs(error).mean(),
        "euclidean": np.linalg.norm(error, axis=-1).mean(),
    }
