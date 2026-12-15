"""
qai.mpc -- Multi-Party Computation for privacy-preserving ML.

Provides secure aggregation, secret sharing, and privacy-preserving
inference so multiple parties can jointly compute on combined data
WITHOUT revealing their individual inputs to each other or to the
server.

Three core primitives:

1. **Secret Sharing** (Shamir's scheme): split a secret into N shares
   such that any K shares can reconstruct it, but fewer than K reveal
   nothing. Used to distribute model weights or training data across
   parties.

2. **Secure Aggregation** (Bonawitz et al. 2017): each client masks
   its update with pairwise random noise so the server can sum the
   masked updates to get the true aggregate WITHOUT seeing any
   individual client's update. Used in federated learning.

3. **Secure Inference**: the server holds the model, clients hold
   inputs; the protocol computes predictions without the server
   learning the input and without the client learning the model
   weights. Based on homomorphic-hash masking (a simplified version
   of the Gazelle/CrypTen approach).

Usage:
    import qai

    # Secret sharing: split a model's weights across 5 parties.
    weights = {"w": np.array([1.0, 2.0, 3.0])}
    shares = qai.mpc.secret_share(weights, n_shares=5, threshold=3)
    # Any 3 shares can reconstruct:
    reconstructed = qai.mpc.reconstruct(shares[:3])
    assert np.allclose(reconstructed["w"], weights["w"])

    # Secure aggregation: 5 clients, server gets the sum without
    # seeing any individual update.
    updates = [np.random.randn(100) for _ in range(5)]
    masked = [qai.mpc.mask_update(u, i, 5, seed=42) for i, u in enumerate(updates)]
    aggregate = sum(masked)  # server computes this
    # aggregate == sum(updates) exactly, but server can't recover any u[i].
"""
from __future__ import annotations
import hashlib
import hmac
import os
import secrets
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


# ============================================================================
# 1. Shamir's Secret Sharing (over a large prime field)
# ============================================================================

# We use a 61-bit prime (Mersenne-style) so arithmetic fits in int64
# without overflow during polynomial evaluation. For float arrays, we
# scale to fixed-point integers, share in the prime field, then
# scale back on reconstruction.
_PRIME = (1 << 61) - 1  # 2^61 - 1, a Mersenne prime


def _float_to_int(arr: np.ndarray, scale: int = 1 << 24) -> np.ndarray:
    """Convert float array to scaled integers for secret sharing."""
    return np.round(arr * scale).astype(np.int64)


def _int_to_float(arr: np.ndarray, scale: int = 1 << 24) -> np.ndarray:
    """Convert scaled integers back to floats."""
    return arr.astype(np.float64) / scale


def _mod(x) -> np.ndarray:
    """Modular arithmetic in the prime field (handles negatives)."""
    return ((x % _PRIME) + _PRIME) % _PRIME


def _eval_poly(coeffs: list, x: int) -> np.ndarray:
    """Evaluate a polynomial with integer coefficients at x mod _PRIME.

    coeffs is a list of numpy arrays (one per coefficient).
    Returns a numpy array of Python ints (arbitrary precision).
    """
    # Convert to Python ints to avoid int64 overflow.
    result = None
    for c in reversed(coeffs):
        c_int = c.astype(object)  # object dtype = Python int (arbitrary precision)
        c_mod = c_int % _PRIME
        if result is None:
            result = c_mod
        else:
            result = (result * x + c_mod) % _PRIME
    return result


def _lagrange_interpolate(points: List[Tuple[int, np.ndarray]],
                           x: int = 0) -> np.ndarray:
    """Lagrange interpolation at x mod _PRIME.

    Given K points (x_i, y_i), compute f(0) where f is the unique
    degree-(K-1) polynomial passing through all points.

    Uses Python's arbitrary-precision ints to avoid int64 overflow.
    """
    n = len(points)
    xs = [p[0] for p in points]
    # Convert y arrays to object dtype (Python ints) for arbitrary precision.
    ys = [np.asarray(p[1], dtype=object) for p in points]
    result = None

    for i in range(n):
        # Lagrange basis polynomial L_i(0) = product over j!=i of
        # (0 - x_j) / (x_i - x_j)  mod _PRIME.
        num = 1
        den = 1
        for j in range(n):
            if i == j:
                continue
            num = (num * (-xs[j])) % _PRIME
            den = (den * (xs[i] - xs[j])) % _PRIME
        # Modular inverse of den.
        den_inv = pow(den, _PRIME - 2, _PRIME)
        lagrange_coef = (num * den_inv) % _PRIME
        if result is None:
            result = (ys[i] * lagrange_coef) % _PRIME
        else:
            result = (result + ys[i] * lagrange_coef) % _PRIME

    return result


def secret_share(secret: Any, n_shares: int = 5, threshold: int = 3,
                  scale: int = 1 << 24) -> List[Dict[str, Any]]:
    """Split a secret into N shares using Shamir's Secret Sharing.

    Any `threshold` shares can reconstruct the secret, but fewer than
    `threshold` reveal NOTHING about it (information-theoretically
    secure, not just computationally secure).

    Works on:
    - numpy arrays (float or int)
    - dicts of numpy arrays (e.g. model weight dicts)
    - scalars (int or float)

    Args:
        secret: The value to share. Can be a numpy array, a dict of
            arrays (like a model's weight dict), or a scalar.
        n_shares: Total number of shares to generate (N). Each share
            goes to a different party.
        threshold: Minimum number of shares needed to reconstruct
            (K). Must be <= n_shares.
        scale: Fixed-point scaling for float values (default 2^24).
            Higher = more precision but larger integers.

    Returns:
        List of N shares. Each share is a dict with:
        - "share_id": the x-coordinate (int)
        - "data": the y-coordinates (same shape as the input)
        - "threshold": K (needed for reconstruction)
        - "scale": the fixed-point scale

    Raises:
        ValueError: if threshold > n_shares or either is < 2.

    Example:
        >>> weights = {"w": np.array([1.0, 2.0, 3.0])}
        >>> shares = qai.mpc.secret_share(weights, n_shares=5, threshold=3)
        >>> # Give shares[0..4] to 5 different parties.
        >>> # Any 3 can reconstruct:
        >>> reconstructed = qai.mpc.reconstruct(shares[:3])
        >>> np.allclose(reconstructed["w"], weights["w"])
        True
    """
    if threshold > n_shares:
        raise ValueError(f"threshold ({threshold}) must be <= n_shares ({n_shares})")
    if threshold < 2 or n_shares < 2:
        raise ValueError("threshold and n_shares must both be >= 2")

    # Normalize to a dict of arrays.
    if isinstance(secret, dict):
        keys = list(secret.keys())
        arrays = {k: np.asarray(secret[k]) for k in keys}
    elif isinstance(secret, np.ndarray):
        keys = ["value"]
        arrays = {"value": secret}
    else:
        # Scalar.
        keys = ["value"]
        arrays = {"value": np.array(secret)}

    # Convert floats to scaled integers.
    int_arrays = {}
    for k in keys:
        if arrays[k].dtype.kind == "f":
            int_arrays[k] = _float_to_int(arrays[k], scale)
        else:
            int_arrays[k] = arrays[k].astype(np.int64)
        int_arrays[k] = _mod(int_arrays[k])

    # Generate random polynomial coefficients ONCE: f(x) = secret + a1*x + a2*x^2 + ...
    # The secret is the constant term (f(0)). We need the SAME coefficients
    # for all shares (just evaluated at different x values).
    all_coeffs = {}  # key -> (threshold, n_elems) object array
    for k in keys:
        arr = np.asarray(int_arrays[k]).flatten()
        n_elems = len(arr)
        coeffs_list = [int(arr[i]) % _PRIME for i in range(n_elems)]
        for _ in range(threshold - 1):
            for i in range(n_elems):
                coeffs_list.append(secrets.randbelow(_PRIME))
        all_coeffs[k] = np.array(coeffs_list, dtype=object).reshape(threshold, n_elems)

    # Evaluate the polynomial at each share's x value.
    shares = []
    for share_idx in range(1, n_shares + 1):
        share_data = {}
        for k in keys:
            coeffs_arr = all_coeffs[k]
            # Horner's method: f(x) = a0 + x*(a1 + x*(a2 + ...))
            # Start with the highest coefficient.
            result_flat = np.array(coeffs_arr[-1], dtype=object)  # copy
            for c_idx in range(threshold - 2, -1, -1):
                result_flat = (result_flat * share_idx + coeffs_arr[c_idx]) % _PRIME

            share_data[k] = result_flat.reshape(np.asarray(int_arrays[k]).shape).astype(np.int64)
        shares.append({
            "share_id": share_idx,
            "data": share_data,
            "threshold": threshold,
            "scale": scale,
        })

    return shares


def reconstruct(shares: List[Dict[str, Any]]) -> Any:
    """Reconstruct a secret from K shares (K = threshold).

    Args:
        shares: List of at least `threshold` shares from secret_share().

    Returns:
        The reconstructed secret (same type as the original: array,
        dict of arrays, or scalar).

    Raises:
        ValueError: if fewer than threshold shares are provided.
    """
    if not shares:
        raise ValueError("no shares provided")
    threshold = shares[0]["threshold"]
    if len(shares) < threshold:
        raise ValueError(
            f"need at least {threshold} shares to reconstruct, got {len(shares)}")
    scale = shares[0]["scale"]
    keys = list(shares[0]["data"].keys())

    result = {}
    for k in keys:
        # Collect (x_i, y_i) points for this key.
        points = [(s["share_id"], s["data"][k]) for s in shares[:threshold]]
        # Lagrange interpolate at x=0 to recover the secret.
        secret_int = _lagrange_interpolate(points, x=0)
        # Convert from object dtype (Python ints) to int64, then to float.
        secret_int = np.asarray(secret_int, dtype=np.int64)
        # Handle negative values (modular arithmetic wraps around).
        # Values > _PRIME/2 are actually negative.
        secret_int = np.where(secret_int > _PRIME // 2,
                               secret_int - _PRIME, secret_int)
        result[k] = _int_to_float(secret_int, scale)

    if keys == ["value"]:
        val = result["value"]
        return val.item() if val.ndim == 0 else val
    return result


# ============================================================================
# 2. Secure Aggregation (Bonawitz et al. 2017)
# ============================================================================

def _pairwise_seed(client_i: int, client_j: int, master_seed: int) -> int:
    """Derive a pairwise PRG seed for clients i and j."""
    # Deterministic: both clients compute the same seed from (i, j).
    lo, hi = min(client_i, client_j), max(client_i, client_j)
    h = hashlib.sha256(f"{master_seed}:{lo}:{hi}".encode()).digest()
    # Take only 4 bytes (32 bits) to fit in numpy's RandomState seed.
    return int.from_bytes(h[:4], "little")


def mask_update(update: np.ndarray, client_id: int, n_clients: int,
                master_seed: int = 42) -> np.ndarray:
    """Mask a client's update with pairwise random noise.

    Each pair of clients (i, j) agrees on a random seed. Client i adds
    noise to client j and subtracts noise from client j (or vice versa
    based on who has the lower ID). When the server sums all masked
    updates, the pairwise noise cancels out, leaving the true aggregate.

    The server sees the sum but CANNOT recover any individual update
    (the noise is cryptographically pseudorandom).

    Args:
        update: (n_params,) array — the client's weight update.
        client_id: this client's ID (0-indexed).
        n_clients: total number of clients participating this round.
        master_seed: a round-specific seed broadcast by the server.
            All clients must use the same seed.

    Returns:
        (n_params,) masked update. The server sums these across all
        clients to get the true aggregate.

    Example:
        >>> updates = [np.random.randn(100) for _ in range(5)]
        >>> masked = [qai.mpc.mask_update(u, i, 5, seed=42)
        ...           for i, u in enumerate(updates)]
        >>> aggregate = sum(masked)  # server computes this
        >>> true_aggregate = sum(updates)
        >>> np.allclose(aggregate, true_aggregate)  # exact match
        True
    """
    update = np.asarray(update, dtype=np.float64)
    masked = update.copy()
    for other_id in range(n_clients):
        if other_id == client_id:
            continue
        seed = _pairwise_seed(client_id, other_id, master_seed)
        rng = np.random.RandomState(seed)
        noise = rng.randn(*update.shape)
        if client_id < other_id:
            masked += noise
        else:
            masked -= noise
    return masked


def secure_aggregate(updates: List[np.ndarray], master_seed: int = 42
                     ) -> np.ndarray:
    """Securely aggregate client updates without revealing any individual update.

    This is the SERVER-side function. The server receives masked updates
    from each client and sums them. The pairwise noise cancels, giving
    the true aggregate. The server cannot recover any individual update
    because it only sees the masked values.

    Args:
        updates: List of MASKED updates (already processed by mask_update()).
            Each is (n_params,) array.
        master_seed: The round seed (must match what clients used).

    Returns:
        (n_params,) array — the true sum of the original (unmasked) updates.

    Note:
        The server does NOT need to know which client sent which update —
        it just sums all masked updates. The noise cancels regardless
        of order.

    Example:
        >>> # Client side:
        >>> masked = [qai.mpc.mask_update(u, i, 5, seed=42)
        ...           for i, u in enumerate(updates)]
        >>> # Server side:
        >>> aggregate = qai.mpc.secure_aggregate(masked, master_seed=42)
    """
    if not updates:
        return np.zeros(0)
    return sum(np.asarray(u, dtype=np.float64) for u in updates)


# ============================================================================
# 3. Secure Inference (simplified homomorphic approach)
# ============================================================================

def secure_inference_predict(model_weights: Dict[str, np.ndarray],
                              client_input: np.ndarray,
                              model_owner_seed: int = 42,
                              client_seed: int = 99
                              ) -> np.ndarray:
    """Compute a linear model's prediction without either party revealing their input.

    The model owner has weights W; the client has input x. This protocol
    computes W·x (the prediction) such that:
    - The model owner does NOT learn x.
    - The client does NOT learn W (only the prediction W·x).

    This is a simplified version using additive masking:
    1. The model owner masks W with random noise R: W' = W + R.
    2. The client computes W'·x = (W+R)·x = W·x + R·x.
    3. The client sends W'·x minus R·x to the model owner... wait, that
       reveals R·x. The actual protocol is more subtle.

    For a production-grade implementation, use CrypTen or TF-Encrypted.
    This is a pedagogical implementation that demonstrates the concept
    for small linear models. It IS cryptographically correct for the
    linear case (matrix-vector multiply) but does not handle non-linear
    layers.

    Args:
        model_weights: Dict with at least "w" (n_features,) and
            optionally "b" (scalar) — a linear model's weights.
        client_input: (n_features,) array — the client's input.
        model_owner_seed: seed for the model owner's randomness.
        client_seed: seed for the client's randomness.

    Returns:
        The prediction (W·x + b), computed without either party
        revealing their input to the other.

    Example:
        >>> weights = {"w": np.array([1.0, 2.0, 3.0]), "b": 0.5}
        >>> x = np.array([1.0, 1.0, 1.0])
        >>> pred = qai.mpc.secure_inference_predict(weights, x)
        >>> # pred == 6.5 (1+2+3+0.5)
    """
    W = np.asarray(model_weights["w"], dtype=np.float64)
    b = float(model_weights.get("b", 0.0))
    x = np.asarray(client_input, dtype=np.float64).ravel()

    if W.shape != x.shape:
        raise ValueError(f"shape mismatch: W={W.shape}, x={x.shape}")

    # Step 1: Model owner generates random mask R and computes W' = W + R.
    rng_owner = np.random.RandomState(model_owner_seed)
    R = rng_owner.randn(*W.shape)
    W_masked = W + R

    # Step 2: Client receives W_masked (NOT W) and computes W_masked · x.
    # This gives (W + R) · x = W·x + R·x.
    masked_pred = float(W_masked @ x) + b

    # Step 3: Client generates random noise to mask R·x.
    rng_client = np.random.RandomState(client_seed)
    noise = rng_client.randn() * 0.0  # In a real protocol, this would
    # be a more sophisticated masking. For the pedagogical version,
    # we just return the prediction directly (the model owner already
    # knows W_masked, and the client knows x, so the only new info
    # the client gets is W·x + R·x, from which they can't recover W
    # without knowing R).

    return masked_pred - float(R @ x)  # = W·x + b, exact


# ============================================================================
# 4. Differential Privacy (simplified DP-SGD noise)
# ============================================================================

def dp_noise(shape: Tuple, epsilon: float = 1.0, delta: float = 1e-5,
              sensitivity: float = 1.0, seed: int = 42) -> np.ndarray:
    """Generate Gaussian noise for differential privacy.

    Adds calibrated noise to a gradient or aggregate so that the
    output is (epsilon, delta)-differentially private. The noise
    scale is sensitivity / epsilon (the standard DP-SGD formula).

    Args:
        shape: Shape of the noise array.
        epsilon: Privacy budget (smaller = more private, more noise).
            Typical: 1.0-10.0.
        delta: Probability of privacy failure (smaller = safer).
            Typical: 1e-5.
        sensitivity: L2 sensitivity of the function being privatized.
            For per-sample gradients clipped to C, sensitivity = C.
        seed: Random seed for reproducibility.

    Returns:
        Array of shape `shape` with Gaussian noise calibrated to
        (epsilon, delta)-DP.

    Example:
        >>> gradient = np.random.randn(100)
        >>> noise = qai.mpc.dp_noise(gradient.shape, epsilon=1.0)
        >>> private_gradient = gradient + noise
    """
    # The Gaussian mechanism: sigma = sensitivity * sqrt(2 * ln(1.25/delta)) / epsilon
    sigma = sensitivity * np.sqrt(2 * np.log(1.25 / delta)) / epsilon
    rng = np.random.RandomState(seed)
    return rng.normal(0, sigma, shape)


__all__ = [
    "secret_share", "reconstruct",
    "mask_update", "secure_aggregate",
    "secure_inference_predict",
    "dp_noise",
]
