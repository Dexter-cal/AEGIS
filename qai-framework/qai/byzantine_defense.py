"""
qai.byzantine_defense — Byzantine-robust aggregation for federated learning.

Detects and filters malicious client updates using three classical
Byzantine-robust aggregation rules:
  - Krum (Blanchard et al. 2017)
  - Trimmed Mean (Yin et al. 2018)
  - Median (Yin et al. 2018)

Usage:
    from qai.byzantine_defense import byzantine_robust_aggregate

    # In a federated round, replace FedAvg with:
    global_weights = byzantine_robust_aggregate(
        updates, rule="krum", n_byzantine=2
    )
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


def _flatten(weights: Dict[str, np.ndarray]) -> np.ndarray:
    """Flatten a weight dict into a single 1-D vector."""
    return np.concatenate([np.asarray(v, dtype=np.float64).ravel() for v in weights.values()])


def _unflatten(flat: np.ndarray, template: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Unflatten a 1-D vector back into a weight dict matching template shapes."""
    result = {}
    idx = 0
    for key, val in template.items():
        size = np.asarray(val).size
        result[key] = flat[idx:idx + size].reshape(np.asarray(val).shape)
        idx += size
    return result


def krum(updates: List[Dict[str, np.ndarray]], n_byzantine: int = 1) -> Dict[str, np.ndarray]:
    """Krum aggregation rule (Blanchard et al. 2017).

    For each update, compute the sum of distances to its n-f-2 closest
    neighbors (n=total, f=byzantine). Pick the update with the smallest score.

    Args:
        updates: list of client weight dicts
        n_byzantine: estimated number of Byzantine (malicious) clients

    Returns:
        The selected weight dict (single best update).
    """
    n = len(updates)
    if n <= 2:
        return updates[0]

    f = min(n_byzantine, n - 2)
    m = n - f - 2  # number of closest neighbors to consider

    # Flatten each update
    flat_updates = [_flatten(u) for u in updates]

    # Try the C-accelerated version first (10-50x faster for n_clients
    # in the 10-1000 range typical of federated learning).
    try:
        from .cbridge_ml import krum_select
        flat_arr = np.array(flat_updates, dtype=np.float64)
        if flat_arr.ndim == 2 and flat_arr.shape[0] == n:
            best_idx, scores = krum_select(flat_arr, n_byzantine=f)
            return updates[best_idx]
    except Exception:
        pass

    # Python fallback: O(n^2) pairwise distance loop.
    scores = []
    for i in range(n):
        distances = []
        for j in range(n):
            if i == j:
                continue
            dist = float(np.sum((flat_updates[i] - flat_updates[j]) ** 2))
            distances.append(dist)
        distances.sort()
        # Sum of m closest distances
        score = sum(distances[:max(m, 1)])
        scores.append(score)

    # Pick the update with the smallest Krum score
    best_idx = int(np.argmin(scores))
    return updates[best_idx]


def trimmed_mean(updates: List[Dict[str, np.ndarray]], trim_ratio: float = 0.1) -> Dict[str, np.ndarray]:
    """Coordinate-wise trimmed mean (Yin et al. 2018).

    For each parameter coordinate, sort the values across all clients
    and remove the top and bottom trim_ratio before averaging.

    Args:
        updates: list of client weight dicts
        trim_ratio: fraction to trim from each end (0.1 = 10%)

    Returns:
        Aggregated weight dict.
    """
    if len(updates) <= 2:
        # Average normally for small groups
        return _average(updates)

    # Stack all updates coordinate-wise
    template = updates[0]
    result = {}
    for key in template:
        stacked = np.stack([np.asarray(u[key], dtype=np.float64) for u in updates])
        # Trim along the client axis (axis=0)
        n = stacked.shape[0]
        k = int(n * trim_ratio)
        if k > 0 and n > 2 * k:
            sorted_arr = np.sort(stacked, axis=0)
            trimmed = sorted_arr[k:n-k]
            result[key] = trimmed.mean(axis=0)
        else:
            result[key] = stacked.mean(axis=0)
    return result


def median_aggregate(updates: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Coordinate-wise median (Yin et al. 2018).

    For each parameter coordinate, take the median across all clients.

    Args:
        updates: list of client weight dicts

    Returns:
        Aggregated weight dict (median per coordinate).
    """
    template = updates[0]
    result = {}
    for key in template:
        stacked = np.stack([np.asarray(u[key], dtype=np.float64) for u in updates])
        result[key] = np.median(stacked, axis=0)
    return result


def _average(updates: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Standard FedAvg (for comparison / fallback)."""
    template = updates[0]
    result = {}
    for key in template:
        stacked = np.stack([np.asarray(u[key], dtype=np.float64) for u in updates])
        result[key] = stacked.mean(axis=0)
    return result


def byzantine_robust_aggregate(
    updates: List[Dict[str, np.ndarray]],
    rule: str = "krum",
    n_byzantine: int = 1,
    trim_ratio: float = 0.1,
) -> Dict[str, np.ndarray]:
    """Aggregate client updates using a Byzantine-robust rule.

    Args:
        updates: list of client weight dicts
        rule: "krum", "trimmed_mean", "median", or "fedavg" (baseline)
        n_byzantine: estimated number of malicious clients (for Krum)
        trim_ratio: trim fraction (for trimmed_mean)

    Returns:
        Aggregated weight dict.

    Raises:
        ValueError: if rule is unknown or updates list is empty.
    """
    if not updates:
        raise ValueError(
            "[WHAT] No client updates to aggregate\n"
            "[WHY] The updates list is empty\n"
            "[FIX] Pass at least one client update"
        )

    if rule == "krum":
        return krum(updates, n_byzantine)
    elif rule == "trimmed_mean":
        return trimmed_mean(updates, trim_ratio)
    elif rule == "median":
        return median_aggregate(updates)
    elif rule == "fedavg":
        return _average(updates)
    else:
        raise ValueError(
            f"[WHAT] Unknown aggregation rule {rule!r}\n"
            f"[WHY] Must be 'krum', 'trimmed_mean', 'median', or 'fedavg'\n"
            f"[FIX] Use one of the supported rules"
        )


def detect_anomalous_updates(
    updates: List[Dict[str, np.ndarray]],
    threshold_std: float = 3.0,
) -> List[int]:
    """Flag client updates that are statistical outliers.

    Computes the L2 norm of each update's deviation from the mean,
    and flags any that are more than threshold_std standard deviations away.

    Args:
        updates: list of client weight dicts
        threshold_std: number of std devs to flag as anomalous

    Returns:
        List of indices of anomalous updates.
    """
    if len(updates) <= 2:
        return []

    flat = np.stack([_flatten(u) for u in updates])
    mean = flat.mean(axis=0)
    deviations = np.linalg.norm(flat - mean, axis=1)

    mean_dev = float(deviations.mean())
    std_dev = float(deviations.std())

    if std_dev < 1e-10:
        return []

    z_scores = (deviations - mean_dev) / std_dev
    anomalies = [i for i, z in enumerate(z_scores) if abs(z) > threshold_std]
    return anomalies


__all__ = [
    "byzantine_robust_aggregate", "krum", "trimmed_mean",
    "median_aggregate", "detect_anomalous_updates",
]
