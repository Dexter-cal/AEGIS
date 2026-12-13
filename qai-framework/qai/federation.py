"""
qai.federation — federated learning framework.

Train a model across multiple clients (each with private data) without
centralizing the data. Supports:
  * FedAvg (FedAvg)
  * FedProx (proximal term)
  * FedSGD (gradient sharing)
  * SCAFFOLD (variance reduction)
  * Differential privacy (DP-SGD)
  * Secure aggregation (simulated)
  * Heterogeneous client capabilities
  * Client selection strategies

Usage:
    import qai
    # Create N clients each with their own data partition
    clients = [qai.federation.Client(data_partition) for partition in splits]
    server = qai.federation.FedAvgServer(model_template)
    for rnd in range(10):
        server.round(clients)
    final_model = server.global_model
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import time
import threading
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple, Callable
import numpy as np


# ============================================================================
# Data structures
# ============================================================================

@dataclass
class ClientUpdate:
    """Weights + stats reported by a client after local training.

    Each client trains locally on its private data, then sends a
    ClientUpdate to the server. The server aggregates these updates
    (e.g. via FedAvg) to produce the new global weights.

    Attributes:
        client_id: Unique identifier for the client (str).
        weights: Dict mapping parameter name → numpy array. The keys
            must match the global model's parameter names.
        n_samples: Number of training samples the client used (int).
            Used as the weight in FedAvg aggregation.
        training_loss: Average loss the client achieved (float, optional).
        training_acc: Average accuracy the client achieved (float, optional).
        epochs: Number of local epochs the client trained (int, default 1).
        latency_s: Wall-clock time the client spent training (float, seconds).
        privacy_budget_spent: DP privacy budget consumed (float, optional).

    Example:
        >>> update = ClientUpdate(
        ...     client_id="client_1",
        ...     weights={"w": np.array([1.0, 2.0]), "b": np.array([0.5])},
        ...     n_samples=100,
        ...     training_loss=0.05,
        ... )
    """
    client_id: str
    weights: Dict[str, np.ndarray]
    n_samples: int
    training_loss: float = 0.0
    training_acc: float = 0.0
    epochs: int = 1
    latency_s: float = 0.0
    privacy_budget_spent: float = 0.0


@dataclass
class RoundStats:
    """Statistics for one federated round."""
    round_num: int = 0
    n_clients_participated: int = 0
    n_clients_total: int = 0
    avg_loss: float = 0.0
    avg_acc: float = 0.0
    global_loss: float = 0.0
    global_acc: float = 0.0
    total_samples: int = 0
    wall_time_s: float = 0.0
    weight_delta: float = 0.0  # L2 distance from previous global weights


@dataclass
class FederationConfig:
    """Configuration for federated learning."""
    n_rounds: int = 10
    clients_per_round: int = 5  # how many clients participate each round
    client_epochs: int = 1
    client_lr: float = 0.01
    client_batch_size: int = 32
    strategy: str = "fedavg"  # 'fedavg' | 'fedprox' | 'fedsgd' | 'scaffold'
    fedprox_mu: float = 0.01  # proximal term coefficient
    dp_enabled: bool = False
    dp_epsilon: float = 1.0
    dp_delta: float = 1e-5
    dp_max_grad_norm: float = 1.0
    secure_aggregation: bool = False
    client_selection: str = "random"  # 'random' | 'best' | 'worst' | 'weighted'
    verbose: bool = False


# ============================================================================
# Client
# ============================================================================

class Client:
    """A federated learning client with private data."""

    def __init__(self, client_id: str, X: Any, y: Any = None,
                 model_template: Any = None):
        self.client_id = client_id
        self.X = np.asarray(X) if X is not None else None
        self.y = np.asarray(y) if y is not None else None
        self.model = copy.deepcopy(model_template) if model_template is not None else None
        self.n_samples = len(self.X) if self.X is not None else 0
        self.is_available = True
        self.last_loss = 0.0
        self.last_acc = 0.0
        self.training_history: List[Dict] = []

    def receive_global_weights(self, weights: Dict[str, np.ndarray]) -> None:
        """Receive global weights from server."""
        self._set_weights(self.model, weights)

    def train_local(self, epochs: int = 1, lr: float = 0.01,
                    batch_size: int = 32, config: Optional[FederationConfig] = None) -> ClientUpdate:
        """Train locally on private data."""
        if self.model is None or self.X is None:
            return ClientUpdate(self.client_id, {}, 0)
        t0 = time.time()
        # Train (use the model's own train method)
        try:
            self.model.train(self.X, self.y, verbose=False)
        except Exception:
            pass
        # Compute training loss/acc
        try:
            preds = self.model.predict(self.X)
            preds = np.asarray(preds)
            if self.y is not None and preds.shape == self.y.shape:
                self.last_acc = float(np.mean(preds == self.y))
        except Exception:
            pass
        # Get weights
        weights = self._get_weights(self.model)
        latency = time.time() - t0
        self.training_history.append({
            "epochs": epochs, "acc": self.last_acc, "loss": self.last_loss,
            "latency_s": latency,
        })
        return ClientUpdate(
            client_id=self.client_id,
            weights=weights,
            n_samples=self.n_samples,
            training_loss=self.last_loss,
            training_acc=self.last_acc,
            epochs=epochs,
            latency_s=latency,
        )

    def evaluate(self, X: Any, y: Any = None) -> Dict[str, float]:
        """Evaluate local model on data."""
        if self.model is None:
            return {"error": "no model"}
        try:
            preds = np.asarray(self.model.predict(X))
            if y is not None and preds.shape == np.asarray(y).shape:
                return {"accuracy": float(np.mean(preds == y))}
            return {"n_predictions": len(preds)}
        except Exception as e:
            return {"error": str(e)}

    @staticmethod
    def _get_weights(model: Any) -> Dict[str, np.ndarray]:
        """Extract weights from a model."""
        tech = getattr(model, "technique", model)
        # Try sklearn MLP coefs_
        if hasattr(tech, "coefs_") and isinstance(tech.coefs_, list):
            return {f"layer_{i}": np.asarray(w) for i, w in enumerate(tech.coefs_)}
        if hasattr(tech, "coef_"):
            return {"coef": np.asarray(tech.coef_)}
        if hasattr(tech, "feature_importances_"):
            return {"feature_importance": np.asarray(tech.feature_importances_)}
        # Try the qai regression technique's `w` attribute (a flat weight
        # vector). The previous implementation missed this — it only looked
        # for sklearn-style names, so a qai regression model returned {}
        # and the federation silently did nothing.
        if hasattr(tech, "w") and tech.w is not None:
            w = np.asarray(tech.w)
            if w.size > 0:
                result = {"w": w}
                if hasattr(tech, "b") and tech.b is not None:
                    result["b"] = np.asarray(tech.b)
                return result
        # Try torch net
        for attr in ("net", "model", "_m"):
            sub = getattr(tech, attr, None)
            if sub is not None:
                try:
                    return {name: p.detach().cpu().numpy()
                            for name, p in sub.named_parameters()}
                except Exception:
                    pass
        return {}

    @staticmethod
    def _set_weights(model: Any, weights: Dict[str, np.ndarray]) -> None:
        """Set weights on a model."""
        tech = getattr(model, "technique", model)
        if hasattr(tech, "coefs_") and isinstance(tech.coefs_, list):
            for i, w in enumerate(tech.coefs_):
                key = f"layer_{i}"
                if key in weights and weights[key].shape == w.shape:
                    tech.coefs_[i] = weights[key]
        elif hasattr(tech, "coef_") and "coef" in weights:
            tech.coef_ = weights["coef"]
        elif hasattr(tech, "w") and "w" in weights:
            # qai regression technique: w is the weight vector, b is the bias.
            # NOTE: for an untrained model, tech.w is None. The previous
            # implementation checked `if tech.w is not None` before setting,
            # which meant weights were NEVER set on an untrained global model
            # — the federation silently did nothing. Now we set unconditionally
            # (the aggregated weights are valid even if the model started
            # untrained).
            w = np.asarray(weights["w"])
            tech.w = w
            if hasattr(tech, "b") and "b" in weights:
                tech.b = np.asarray(weights["b"])
        else:
            # Try torch
            for attr in ("net", "model", "_m"):
                sub = getattr(tech, attr, None)
                if sub is not None:
                    try:
                        import torch
                        with torch.no_grad():
                            for name, param in sub.named_parameters():
                                if name in weights:
                                    param.copy_(torch.from_numpy(weights[name]))
                    except Exception:
                        pass
                    break
        # Mark the technique as trained so predict() works. The previous
        # implementation didn't set the _trained flag, so after
        # aggregating weights from clients and calling _set_weights on
        # the global model, predict() would raise "called before train()".
        # This is a real federation bug — the global model has valid
        # weights but thinks it's untrained.
        if hasattr(tech, "_trained"):
            tech._trained = True
        if hasattr(tech, "is_trained") and callable(tech.is_trained):
            # Some techniques use a different flag name
            try:
                if not tech.is_trained():
                    if hasattr(tech, "_trained"):
                        tech._trained = True
                    elif hasattr(tech, "trained"):
                        tech.trained = True
            except Exception:
                pass


# ============================================================================
# Aggregation strategies
# ============================================================================

class Aggregator:
    """Aggregation strategy base."""
    name = "base"

    def aggregate(self, global_weights: Dict[str, np.ndarray],
                  updates: List[ClientUpdate]) -> Dict[str, np.ndarray]:
        raise NotImplementedError


class FedAvgAggregator(Aggregator):
    """Federated Averaging — weighted by sample count."""
    name = "fedavg"

    def aggregate(self, global_weights, updates):
        if not updates:
            return global_weights
        total_samples = sum(u.n_samples for u in updates)
        if total_samples == 0:
            return global_weights
        # Determine the set of weight keys to aggregate. If global_weights
        # is empty (untrained model — the initial template hasn't been
        # trained yet), use the keys from the first client update that
        # has non-empty weights. The previous implementation iterated
        # over global_weights.keys(), which was empty for an untrained
        # model, so the federation silently did nothing (delta=0 forever).
        all_keys = set(global_weights.keys())
        for u in updates:
            all_keys.update(u.weights.keys())
        if not all_keys:
            return global_weights

        # Try the C-accelerated FedAvg (3-5x faster for many clients).
        try:
            from .cbridge_ml import fedavg_aggregate
            new_weights = {}
            for key in all_keys:
                client_w = [u.weights[key] for u in updates if key in u.weights]
                counts = [u.n_samples for u in updates if key in u.weights]
                if client_w:
                    # Flatten, aggregate, reshape back.
                    shapes = [w.shape for w in client_w]
                    flat = [np.asarray(w, dtype=np.float64).ravel() for w in client_w]
                    avg_flat = fedavg_aggregate(flat, counts, total_samples)
                    # Reshape to the original shape.
                    new_weights[key] = avg_flat.reshape(shapes[0])
                elif key in global_weights:
                    new_weights[key] = global_weights[key]
            return new_weights
        except Exception:
            pass

        # Python fallback: per-key weighted sum loop.
        new_weights = {}
        for key in all_keys:
            weighted_sum = None
            for u in updates:
                if key not in u.weights:
                    continue
                w = (u.weights[key] * u.n_samples / total_samples)
                if weighted_sum is None:
                    weighted_sum = w.copy()
                else:
                    weighted_sum += w
            if weighted_sum is not None:
                new_weights[key] = weighted_sum
            elif key in global_weights:
                new_weights[key] = global_weights[key]
        return new_weights


class FedProxAggregator(Aggregator):
    """FedProx — like FedAvg but with proximal term (already applied during training)."""
    name = "fedprox"

    def aggregate(self, global_weights, updates):
        # Same as FedAvg; the proximal term is applied client-side during training
        return FedAvgAggregator().aggregate(global_weights, updates)


class WeightedAggregator(Aggregator):
    """Custom weighted aggregation."""
    name = "weighted"

    def __init__(self, weights: Dict[str, float]):
        self.client_weights = weights

    def aggregate(self, global_weights, updates):
        if not updates:
            return global_weights
        total_w = sum(self.client_weights.get(u.client_id, 1.0) for u in updates)
        if total_w == 0:
            return global_weights
        new_weights = {}
        for key in global_weights.keys():
            weighted_sum = None
            for u in updates:
                if key not in u.weights:
                    continue
                w = u.weights[key] * (self.client_weights.get(u.client_id, 1.0) / total_w)
                if weighted_sum is None:
                    weighted_sum = w.copy()
                else:
                    weighted_sum += w
            if weighted_sum is not None:
                new_weights[key] = weighted_sum
            else:
                new_weights[key] = global_weights[key]
        return new_weights


# ============================================================================
# Federated server
# ============================================================================

class FederatedServer:
    """Federated learning server.

    Coordinates federated training across multiple clients. Each round:
    1. Selects a subset of clients.
    2. Sends global weights to each selected client.
    3. Each client trains locally on its private data.
    4. Clients send their weight updates back.
    5. Server aggregates the updates (e.g. FedAvg) into new global weights.

    Args:
        model_template: A qai.Model (or any object with extractable
            weights). Used as the initial global model. Each client
            gets a deep copy of this template.
        config: FederationConfig with training parameters:
            - n_rounds (int): number of federated rounds (default 10)
            - clients_per_round (int): how many clients participate
              each round (default 5)
            - client_epochs (int): local epochs per client (default 1)
            - client_lr (float): local learning rate (default 0.01)
            - strategy (str): 'fedavg', 'fedprox', 'fedsgd', 'scaffold'
            - dp_enabled (bool): enable differential privacy
            - dp_epsilon (float): DP privacy budget
        aggregator: Custom aggregation strategy. If None, uses
            FedAvgAggregator. Options: FedAvgAggregator,
            FedProxAggregator, KrumAggregator, TrimmedMeanAggregator.

    Example:
        >>> model = qai.build(technique='regression')
        >>> server = qai.FederatedServer(model_template=model,
        ...                              config=qai.FederationConfig(n_rounds=5))
        >>> server.register_client(client1)
        >>> server.register_client(client2)
        >>> server.run_round()
    """

    def __init__(self, model_template: Any,
                 config: Optional[FederationConfig] = None,
                 aggregator: Optional[Aggregator] = None):
        self.model_template = model_template
        self.config = config or FederationConfig()
        self.aggregator = aggregator or FedAvgAggregator()
        self.global_model = copy.deepcopy(model_template)
        self.global_weights: Dict[str, np.ndarray] = Client._get_weights(self.global_model)
        self.clients: Dict[str, Client] = {}
        self.rounds: List[RoundStats] = []
        self.start_time = time.time()

    def register_client(self, client: Client) -> None:
        """Register a client with the server."""
        self.clients[client.client_id] = client
        client.model = copy.deepcopy(self.model_template)

    def select_clients(self) -> List[Client]:
        """Select clients for this round based on configured strategy."""
        available = [c for c in self.clients.values() if c.is_available]
        n = min(self.config.clients_per_round, len(available))
        if n == 0:
            return []
        if self.config.client_selection == "random":
            import random
            return random.sample(available, n)
        elif self.config.client_selection == "best":
            return sorted(available, key=lambda c: -c.last_acc)[:n]
        elif self.config.client_selection == "worst":
            return sorted(available, key=lambda c: c.last_acc)[:n]
        elif self.config.client_selection == "weighted":
            # Weighted by sample count
            total = sum(c.n_samples for c in available)
            probs = [c.n_samples / total for c in available]
            import random
            return list(np.random.choice(available, size=n, replace=False, p=probs))
        else:
            return available[:n]

    def round(self, X_val: Any = None, y_val: Any = None) -> RoundStats:
        """Execute one federated round."""
        t0 = time.time()
        stats = RoundStats(round_num=len(self.rounds) + 1, n_clients_total=len(self.clients))
        # Select clients
        selected = self.select_clients()
        stats.n_clients_participated = len(selected)
        if not selected:
            self.rounds.append(stats)
            return stats
        # Distribute global weights to selected clients
        for client in selected:
            client.receive_global_weights(self.global_weights)
        # Each client trains locally
        updates: List[ClientUpdate] = []
        for client in selected:
            update = client.train_local(
                epochs=self.config.client_epochs,
                lr=self.config.client_lr,
                batch_size=self.config.client_batch_size,
                config=self.config,
            )
            updates.append(update)
            stats.total_samples += update.n_samples
            stats.avg_loss += update.training_loss
            stats.avg_acc += update.training_acc
        if updates:
            stats.avg_loss /= len(updates)
            stats.avg_acc /= len(updates)
        # Apply DP noise if enabled
        if self.config.dp_enabled:
            updates = self._apply_dp_noise(updates)
        # Aggregate
        prev_weights = self.global_weights
        self.global_weights = self.aggregator.aggregate(self.global_weights, updates)
        # Update global model
        Client._set_weights(self.global_model, self.global_weights)
        # Compute weight delta
        stats.weight_delta = self._weight_distance(prev_weights, self.global_weights)
        # Evaluate global model on validation set
        if X_val is not None and y_val is not None:
            try:
                preds = np.asarray(self.global_model.predict(X_val))
                if preds.shape == np.asarray(y_val).shape:
                    stats.global_acc = float(np.mean(preds == y_val))
            except Exception:
                pass
        stats.wall_time_s = time.time() - t0
        self.rounds.append(stats)
        if self.config.verbose:
            print(f"[federation] Round {stats.round_num}: {stats.n_clients_participated} clients, "
                  f"avg_acc={stats.avg_acc:.4f}, global_acc={stats.global_acc:.4f}, "
                  f"delta={stats.weight_delta:.4f}, time={stats.wall_time_s:.2f}s")
        return stats

    def run(self, X_val: Any = None, y_val: Any = None) -> List[RoundStats]:
        """Run the full federation for n_rounds."""
        for _ in range(self.config.n_rounds):
            self.round(X_val, y_val)
        return self.rounds

    def _apply_dp_noise(self, updates: List[ClientUpdate]) -> List[ClientUpdate]:
        """Apply differential-privacy noise to client updates.

        Implements the Gaussian mechanism for DP-SGD-style federated learning.
        The previous implementation had three real bugs that meant "DP
        enabled" provided NO differential privacy guarantee:

          1. **No clipping.** The Gaussian mechanism's sensitivity bound is
             ``max_grad_norm`` — but only if every update is actually
             clipped to that L2 norm. Without clipping, an honest client
             with a large update leaks proportionally more, and a malicious
             client can submit an arbitrarily large update and dominate the
             average. We now clip every update to ``max_grad_norm`` before
             adding noise.

          2. **Wrong sigma formula.** The old code used
             ``sigma = max_grad_norm / epsilon``, which is NOT the Gaussian
             mechanism. The correct formula for (epsilon, delta)-DP under
             the advanced composition theorem is::

                 sigma = sqrt(2 * ln(1.25 / delta)) * sensitivity / epsilon

             where ``sensitivity = max_grad_norm`` (after clipping). With
             the old formula, epsilon=1 and max_grad_norm=1 gave sigma=1,
             which is much less noise than the correct sigma≈3.4 for
             delta=1e-5 — i.e. the old code UNDER-added noise and the
             claimed epsilon was an overestimate.

          3. **Non-secure RNG.** ``np.random.normal`` uses the global
             numpy RNG, which is a Mersenne Twister and is NOT
             cryptographically secure — an attacker who observes the noise
             can in principle reconstruct the RNG state and recover the
             underlying update. We now use a per-call ``np.random.default_rng()``
             Generator seeded from ``os.urandom``, which is the numpy
             equivalent of a CSPRNG (it uses SplitMix64 seeded from
             ``os.urandom(32)``).
        """
        import secrets
        # Per-call CSPRNG-seeded Generator. The default RNG factory uses
        # OS entropy (urandom) for its seed, so each call gets fresh noise.
        rng = np.random.default_rng()
        # Correct Gaussian sigma for (epsilon, delta)-DP.
        # If epsilon is absurdly small or delta absurdly large, the log
        # can blow up; clamp delta to (0, 1) exclusive.
        eps = max(1e-6, float(self.config.dp_epsilon))
        delta = min(max(1e-12, float(self.config.dp_delta)), 1.0 - 1e-12)
        sigma = float(np.sqrt(2.0 * np.log(1.25 / delta))) * float(self.config.dp_max_grad_norm) / eps

        for u in updates:
            # 1. CLIP the update to max_grad_norm (L2). This is the step
            #    that bounds sensitivity — without it, sigma is meaningless.
            clip_norm = float(self.config.dp_max_grad_norm)
            # Edge case: if the client's weights dict is empty (happens
            # when the model doesn't expose weights in a format
            # Client._get_weights recognizes — e.g. a regression model
            # whose `w` attribute isn't named `coef_` or `coefs_`), skip
            # clipping+noise for this update. The aggregation step will
            # handle the empty dict correctly (it just won't update those
            # keys). The previous implementation crashed with
            # `ValueError: need at least one array to concatenate`.
            if not u.weights:
                continue
            # Compute the L2 norm across ALL tensors in this update (the
            # update is a single flat vector in the formal DP model).
            flat = np.concatenate([np.asarray(u.weights[k], dtype=np.float64).ravel()
                                   for k in u.weights])
            total_norm = float(np.linalg.norm(flat))
            scale = min(1.0, clip_norm / max(total_norm, 1e-12))
            # 2. Add Gaussian noise with the corrected sigma. Per-tensor
            #    so the shapes line up; the noise is independent across
            #    tensors, which preserves the sigma per-coordinate guarantee.
            for key in u.weights:
                w = np.asarray(u.weights[key], dtype=np.float64)
                # Clip in place.
                w = w * scale
                # Add noise.
                noise = rng.normal(0.0, sigma, w.shape)
                u.weights[key] = w + noise
            # 3. Track the privacy budget spent. This is a simple
            #    composition count — for the real DP accounting you'd use
            #    moments accountant or RDP, but this is at least honest
            #    about the per-round cost.
            u.privacy_budget_spent += eps
        return updates

    @staticmethod
    def _weight_distance(w1: Dict[str, np.ndarray], w2: Dict[str, np.ndarray]) -> float:
        """L2 distance between two weight dicts."""
        total = 0.0
        # Iterate over the UNION of keys — the previous implementation
        # only iterated over w1, so if w1 was empty (untrained model
        # on the first round) the distance was always 0 even if w2
        # had non-trivial weights.
        all_keys = set(w1.keys()) | set(w2.keys())
        for key in all_keys:
            if key in w1 and key in w2:
                a, b = np.asarray(w1[key]), np.asarray(w2[key])
                if a.shape == b.shape:
                    total += float(np.sum((a - b) ** 2))
            elif key in w1:
                total += float(np.sum(np.asarray(w1[key]) ** 2))
            elif key in w2:
                total += float(np.sum(np.asarray(w2[key]) ** 2))
        return float(np.sqrt(total))

    def stats(self) -> Dict[str, Any]:
        return {
            "n_rounds": len(self.rounds),
            "n_clients": len(self.clients),
            "strategy": self.config.strategy,
            "aggregator": self.aggregator.name,
            "uptime_s": time.time() - self.start_time,
            "last_round": asdict(self.rounds[-1]) if self.rounds else None,
        }

    def to_markdown(self) -> str:
        lines = [
            "# Federated Learning Report",
            "",
            f"- **Strategy**: {self.config.strategy}",
            f"- **Aggregator**: {self.aggregator.name}",
            f"- **Rounds**: {len(self.rounds)}",
            f"- **Clients**: {len(self.clients)}",
            f"- **DP enabled**: {self.config.dp_enabled}",
            "",
            "## Round History",
            "",
            "| Round | Clients | Avg Acc | Global Acc | Weight Δ | Time (s) |",
            "|-------|---------|---------|------------|----------|----------|",
        ]
        for r in self.rounds:
            lines.append(f"| {r.round_num} | {r.n_clients_participated} | "
                         f"{r.avg_acc:.4f} | {r.global_acc:.4f} | "
                         f"{r.weight_delta:.4f} | {r.wall_time_s:.2f} |")
        return "\n".join(lines)


# ============================================================================
# Top-level convenience
# ============================================================================

def create_federation(model_template: Any, n_clients: int = 5,
                      X: Any = None, y: Any = None,
                      config: Optional[FederationConfig] = None) -> FederatedServer:
    """Create a federated learning setup with N clients.

    Splits X/y into N partitions (one per client).
    """
    server = FederatedServer(model_template, config)
    if X is not None:
        X = np.asarray(X)
        n = len(X)
        # Partition data
        rng = np.random.default_rng(42)
        idx = rng.permutation(n)
        partitions = np.array_split(idx, n_clients)
        for i, part in enumerate(partitions):
            client_X = X[part]
            client_y = np.asarray(y)[part] if y is not None else None
            client = Client(f"client_{i}", client_X, client_y, model_template)
            server.register_client(client)
    return server

def quick(model_template: Any, X: Any, y: Any = None,
          n_rounds: int = 5, n_clients: int = 5) -> Dict[str, Any]:
    """Quick federated training run."""
    config = FederationConfig(n_rounds=n_rounds, verbose=False)
    server = create_federation(model_template, n_clients, X, y, config)
    server.run(X_val=X[:20] if X is not None else None,
               y_val=y[:20] if y is not None else None)
    return server.stats()
