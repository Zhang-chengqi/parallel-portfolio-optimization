import numpy as np


def summarize_times(times):
    """Return mean and sample standard deviation for repeated timings."""
    values = np.asarray(times, dtype=float)
    if values.size == 0:
        raise ValueError("at least one timing is required")
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    return mean, std
