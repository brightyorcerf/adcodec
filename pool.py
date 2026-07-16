"""Frame pooling: (N,512) -> (512,)."""
import numpy as np


def mean(frames: np.ndarray) -> np.ndarray:
    return frames.mean(axis=0)


def early(frames: np.ndarray) -> np.ndarray:
    """Downweight later frames (weight ~ 1/(t+1)): the hook carries signal."""
    w = 1.0 / (np.arange(len(frames)) + 1.0)
    w /= w.sum()
    return (frames * w[:, None]).sum(axis=0)


def max_(frames: np.ndarray) -> np.ndarray:
    return frames.max(axis=0)


POOLS = {"mean": mean, "early": early, "max": max_}
