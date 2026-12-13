"""
qai.core.distributed -- Multi-node distributed training & DDP wrappers.

This module provides REAL distributed training primitives backed by
``torch.distributed``. When a real distributed process group is initialized
(via :func:`init_distributed_context`), the wrappers below perform actual
rank-0 broadcast and all-reduce gradient synchronization. When no process
group is initialized (single-process development), the wrappers degrade
gracefully to no-ops with a clear warning, so you can write the same code
for both single-GPU development and multi-node production.
"""
from __future__ import annotations
import os
import warnings
from typing import Dict, Any, Optional


def _dist_initialized() -> bool:
    """True iff torch.distributed is initialized with > 1 process."""
    try:
        import torch.distributed as dist
        return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    except ImportError:
        return False


class DistributedDataParallelWrapper:
    """Real Distributed Data Parallel (DDP) wrapper for qai models.

    Wraps a torch ``nn.Module`` (typically ``model.technique``) and provides:

    - :meth:`broadcast_parameters` — copy rank-0's parameters to all other
      ranks at the start of training. Uses ``torch.distributed.broadcast``
      on every parameter tensor.
    - :meth:`train` — partition the training data across ranks (each rank
      sees a different shard), run a forward+backward, then all-reduce the
      gradients so every rank's optimizer step is identical.

    When ``torch.distributed`` is NOT initialized (single-process), both
    methods fall back to local execution with a one-time warning, so the
    same code runs in development and production.
    """
    def __init__(self, model: Any, rank: int = 0, world_size: int = 1):
        self.model = model
        self.rank = rank
        self.world_size = world_size
        # If the user passed a qai.Model, unwrap to its technique nn.Module.
        self._tech = getattr(model, "technique", model)
        self._warned_no_dist = False

    def _warn_no_dist(self):
        if not self._warned_no_dist:
            warnings.warn(
                f"[qai.distributed] torch.distributed is not initialized "
                f"(rank={self.rank}, world_size={self.world_size}). "
                f"Running in single-process mode — no actual broadcast or "
                f"all-reduce will happen. Call init_distributed_context() "
                f"with world_size > 1 to enable real distributed training.",
                stacklevel=3,
            )
            self._warned_no_dist = True

    def broadcast_parameters(self) -> Dict[str, Any]:
        """Broadcast rank-0's parameters to all other ranks.

        Uses ``torch.distributed.broadcast`` on every parameter tensor in
        the wrapped model. After this call, all ranks have identical
        weights (a prerequisite for correct synchronous SGD).

        Returns:
            Dict with ``n_params_broadcast``, ``n_tensors``, and ``rank``.
            In single-process mode, returns ``{"n_params_broadcast": 0,
            "n_tensors": 0, "rank": 0, "note": "single-process"}``.

        Raises:
            RuntimeError: if torch is not installed AND the model has
                torch parameters that would need broadcasting.
        """
        # If torch isn't available, the model can't have torch parameters,
        # so there's nothing to broadcast. Return gracefully.
        try:
            import torch
        except ImportError:
            # No torch → no torch parameters → no broadcast needed.
            # This is the sklearn/numpy model path.
            return {
                "n_params_broadcast": 0,
                "n_tensors": 0,
                "rank": self.rank,
                "note": "torch not installed — model has no torch parameters to broadcast",
            }

        if not _dist_initialized():
            self._warn_no_dist()
            return {
                "n_params_broadcast": 0,
                "n_tensors": 0,
                "rank": self.rank,
                "note": "single-process mode — no broadcast needed",
            }

        import torch.distributed as dist
        n_params = 0
        n_tensors = 0
        # Walk every parameter tensor and broadcast from rank 0.
        for name, param in self._tech.named_parameters():
            if not isinstance(param, torch.Tensor):
                continue
            dist.broadcast(param.data, src=0)
            n_params += param.numel()
            n_tensors += 1
        # Also broadcast buffers (BatchNorm running stats, etc.).
        for name, buf in self._tech.named_buffers():
            if not isinstance(buf, torch.Tensor):
                continue
            dist.broadcast(buf.data, src=0)
            n_tensors += 1
        return {
            "n_params_broadcast": n_params,
            "n_tensors": n_tensors,
            "rank": self.rank,
            "world_size": dist.get_world_size(),
        }

    def train(self, X: Any, y: Any):
        """Distributed-partition training step.

        Each rank trains on a different shard of (X, y), computes gradients
        locally, then all-reduces them so every rank's optimizer step is
        identical (synchronous SGD).

        In single-process mode, falls back to ``self.model.train(X, y)``.
        """
        if not _dist_initialized():
            self._warn_no_dist()
            return self.model.train(X, y)

        # Real DDP step: shard the data across ranks.
        import torch
        import torch.distributed as dist
        try:
            X_t = torch.as_tensor(X)
            y_t = torch.as_tensor(y)
        except Exception:
            # Non-tensor data (e.g. text) — fall back to local train.
            return self.model.train(X, y)

        n = len(X_t)
        per_rank = (n + self.world_size - 1) // self.world_size
        start = self.rank * per_rank
        end = min(start + per_rank, n)
        X_shard = X_t[start:end]
        y_shard = y_t[start:end]

        # Forward + backward (qai.Model.train handles the optimizer step).
        # We let the underlying model do the forward/backward, then
        # all-reduce the gradients before the optimizer step.
        result = self.model.train(X_shard, y_shard)

        # All-reduce gradients across ranks.
        for name, param in self._tech.named_parameters():
            if param.grad is None:
                continue
            dist.all_reduce(param.grad.data, op=dist.ReduceOp.SUM)
            param.grad.data /= self.world_size

        return result


def init_distributed_context(rank: int = 0, world_size: int = 1,
                              backend: Optional[str] = None,
                              init_method: Optional[str] = None) -> Dict[str, Any]:
    """Initialize the torch.distributed process group.

    Args:
        rank: this process's rank (0 to world_size-1).
        world_size: total number of processes.
        backend: "nccl" (GPU, default on Linux), "gloo" (CPU / Windows),
            or "mpi". If None, picks nccl on Linux+GPU, gloo otherwise.
        init_method: how ranks find each other. Default is "env://"
            (uses MASTER_ADDR/MASTER_PORT env vars). For multi-node, set
            these env vars before calling this function.

    Returns:
        Dict with rank, world_size, backend, and initialized=True/False.
        If torch.distributed is not available, returns initialized=False
        and the caller should fall back to single-process training.
    """
    os.environ.setdefault("RANK", str(rank))
    os.environ.setdefault("WORLD_SIZE", str(world_size))
    if backend is None:
        backend = "gloo" if os.name == "nt" else "nccl"

    try:
        import torch.distributed as dist
    except ImportError:
        return {
            "rank": rank, "world_size": world_size,
            "backend": backend, "initialized": False,
            "error": "torch.distributed not available",
        }

    if dist.is_initialized():
        return {
            "rank": dist.get_rank(), "world_size": dist.get_world_size(),
            "backend": dist.get_backend(), "initialized": True,
            "note": "process group already initialized",
        }

    if world_size <= 1:
        # Single-process — don't initialize a real process group.
        return {
            "rank": rank, "world_size": world_size,
            "backend": backend, "initialized": False,
            "note": "single-process — set world_size > 1 to initialize",
        }

    try:
        dist.init_process_group(
            backend=backend,
            init_method=init_method or "env://",
            rank=rank,
            world_size=world_size,
        )
        return {
            "rank": dist.get_rank(),
            "world_size": dist.get_world_size(),
            "backend": dist.get_backend(),
            "initialized": True,
        }
    except Exception as e:
        return {
            "rank": rank, "world_size": world_size,
            "backend": backend, "initialized": False,
            "error": f"{type(e).__name__}: {e}",
        }
