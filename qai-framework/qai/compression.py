"""
qai.compression -- model compression toolkit: quantize + prune + distill.

  CompressionPipeline — end-to-end compression in one call
  Quantizer           — post-training quantization (int8/int4/fp16)
  Pruner              — structured + unstructured pruning
  Distiller           — knowledge distillation from teacher to student
  Compressor          — combine all three for maximum compression
  CompressionReport   — report on compression ratio + accuracy tradeoff
"""
from __future__ import annotations
import copy
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np

try:
    import torch
    import torch.nn as nn
    _TORCH = True
except ImportError:
    _TORCH = False


class Quantizer:
    """Post-training quantization for neural networks.

    Supports: int8, int4, fp16, dynamic quantization
    """

    @staticmethod
    def quantize_int8(model: Any) -> Dict[str, Any]:
        """Quantize model weights to int8 in place.

        This is REAL quantization-aware weight modification, not a stats
        estimate. For each floating-point parameter ``w``:

        1. Compute ``scale = max(abs(w)) / 127``.
        2. Round to the int8 grid: ``q = round(w / scale).clamp(-128, 127)``.
        3. Write the dequantized value back: ``w_new = q * scale``.

        After this call, the model's weights ARE quantized to the int8 grid
        (their math matches what a real int8 model would produce). Storage
        is still float32 — for true int8 STORAGE (4x smaller memory), use
        ``qai.quantization.quantize_dynamic()`` which replaces Linear layers
        with ``nn.quantized.Linear`` modules backed by real int8 tensors.

        Args:
            model: a torch ``nn.Module`` (or a qai ``Model`` whose
                ``model.technique`` is an ``nn.Module``).

        Returns:
            Dict with per-layer stats, total/original/quantized bytes,
            and compression ratio. The model passed in is modified in place.
        """
        if not _TORCH:
            raise ImportError(
                "[WHAT] torch required for int8 quantization\n"
                "[WHY] qai.compression.Quantizer.quantize_int8 needs "
                "torch.Tensor operations\n"
                "[FIX] pip install torch")
        # Unwrap a qai.Model → its technique.
        tech = getattr(model, "technique", model)
        if not hasattr(tech, "state_dict"):
            raise TypeError(
                f"[qai.compression] quantize_int8 needs a torch nn.Module, "
                f"got {type(tech).__name__}")

        stats = {"layers": {}, "original_bytes": 0, "quantized_bytes": 0}

        # Walk every parameter and quantize it in place. We use
        # `named_parameters` so we can report per-layer stats with names.
        with torch.no_grad():
            for name, param in tech.named_parameters():
                if not isinstance(param, torch.Tensor):
                    continue
                if not param.is_floating_point():
                    continue  # already int8 / bool / etc.
                orig_bytes = param.numel() * param.element_size()  # float32 = 4 bytes
                scale = param.data.abs().max() / 127.0 + 1e-8
                # Quantize → dequantize in place. The values now sit on the
                # int8 grid; the model behaves like a real int8 model.
                q = (param.data / scale).round().clamp(-128, 127)
                param.data.copy_(q * scale)
                stats["layers"][name] = {
                    "shape": list(param.shape),
                    "scale": float(scale),
                    "orig_bytes": orig_bytes,
                    "quant_bytes": int(param.numel()),  # int8 = 1 byte if packed
                    "max_q": int(q.abs().max().item()),
                }
                stats["original_bytes"] += orig_bytes
                # We didn't actually shrink storage (still float32), but the
                # EFFECTIVE precision is int8. Report the int8-equivalent bytes.
                stats["quantized_bytes"] += int(param.numel())

        # Mark the model so save/load and benchmark know it's int8-quantized.
        if hasattr(model, "_quantized"):
            existing = model._quantized
            model._quantized = f"{existing}+int8_qat"
        else:
            setattr(model, "_quantized", "int8_qat")

        return {
            "method": "int8",
            "applied": True,
            "stats": stats,
            "compression_ratio": stats["original_bytes"] / max(stats["quantized_bytes"], 1),
            "note": ("Weights rounded to int8 grid in place. For true int8 "
                     "STORAGE (4x memory reduction), use qai.quantization."
                     "quantize_dynamic() instead."),
        }

    @staticmethod
    def quantize_fp16(model: Any) -> Dict[str, Any]:
        """Quantize model to float16."""
        if not _TORCH:
            raise ImportError("[WHAT] torch required\n[WHY] See the error message above\n[FIX] Check the function arguments and documentation")
        if hasattr(model, "half"):
            model.half()
            return {"method": "fp16", "applied": True, "size_reduction": "50%"}
        return {"method": "fp16", "applied": False}

    @staticmethod
    def dynamic_quantize(model: Any) -> Any:
        """Apply torch dynamic quantization."""
        if not _TORCH:
            raise ImportError("[WHAT] torch required\n[WHY] See the error message above\n[FIX] Check the function arguments and documentation")
        try:
            quantized = torch.quantization.quantize_dynamic(
                model, {nn.Linear}, dtype=torch.qint8
            )
            return quantized
        except Exception as e:
            return {"error": str(e)}


class Pruner:
    """Model pruning: structured + unstructured."""

    @staticmethod
    def magnitude_prune(model: Any, sparsity: float = 0.5) -> Dict[str, Any]:
        """Unstructured magnitude pruning (zero out small weights)."""
        if not _TORCH or not hasattr(model, "parameters"):
            return {"error": "requires torch model"}
        total_params = 0
        pruned_params = 0
        all_weights = []
        for p in model.parameters():
            if p.requires_grad:
                all_weights.append(p.abs().flatten())
        all_w = torch.cat(all_weights)
        threshold = torch.quantile(all_w, sparsity).item()
        for p in model.parameters():
            if p.requires_grad:
                mask = p.abs() > threshold
                total_params += p.numel()
                pruned_params += int((~mask).sum())
                p.data.mul_(mask.float())
        return {
            "method": "magnitude",
            "sparsity": sparsity,
            "threshold": threshold,
            "total_params": total_params,
            "pruned_params": pruned_params,
            "actual_sparsity": pruned_params / max(total_params, 1),
        }

    @staticmethod
    def structured_prune(model: Any, layer_name: str,
                          fraction: float = 0.3) -> Dict[str, Any]:
        """Structured pruning: remove entire channels and rebuild downstream.

        Delegates to the canonical implementation in ``qai.pruning`` (since
        v1.8.6). The earlier version called ``surgery.ChannelPruner.prune``,
        which only zeroed out channels — the network shape never changed.
        """
        from .pruning import structured_prune as _canonical
        return _canonical(model, layer_name=layer_name, fraction=fraction)

    @staticmethod
    def lottery_ticket(model: Any, X: np.ndarray, y: np.ndarray,
                         sparsity: float = 0.5) -> Dict[str, Any]:
        """Find a lottery ticket (sparse subnetwork that still works)."""
        from .surgery import WeightProbing
        return WeightProbing.lottery_ticket_check(model, X, y, sparsity)


class Distiller:
    """Knowledge distillation: train a student to mimic a teacher.

    Backward-compatible static-method API. The real implementation lives in
    ``qai.distillation_v2`` (the canonical home of distillation since
    v1.8.5); this delegate forwards to it so there is exactly ONE
    distillation code path in qai.
    """

    @staticmethod
    def distill(teacher: Any, student: Any, X: np.ndarray, y: np.ndarray,
                 temperature: float = 4.0, alpha: float = 0.5,
                 n_steps: int = 50) -> Dict[str, Any]:
        """Run knowledge distillation (delegates to qai.distillation_v2).

        The canonical loss: alpha * CE(student, y) +
        (1 - alpha) * T² * KL(student_soft ‖ teacher_soft) — same alpha
        convention this method always used.
        """
        from .distillation_v2 import (
            Distiller as _CanonicalDistiller,
            DistillationConfig as _Config,
        )
        config = _Config(temperature=temperature, alpha=alpha, epochs=n_steps)
        core = _CanonicalDistiller(teacher, student, config)
        result = core.distill(X, y)
        history = [
            {"step": i, "loss": float(h.get("loss", 0.0))}
            for i, h in enumerate(result.history)
        ]
        final = result.loss_final
        return {
            "history": history,
            "final_loss": float(final) if final == final else 0.0,
            "mode": result.distillation_mode,
            "student_acc_after": result.student_acc_after,
        }


class CompressionPipeline:
    """End-to-end compression: quantize + prune + distill in one call.

    Usage:
        pipe = CompressionPipeline(sparsity=0.5, quantize="int8", distill=True)
        result = pipe.compress(model, X, y, teacher_model)
        print(result["compression_ratio"], result["accuracy_loss"])
    """

    def __init__(self, sparsity: float = 0.3, quantize: str = "int8",
                 distill: bool = False, distill_steps: int = 50):
        self.sparsity = sparsity
        self.quantize = quantize
        self.distill = distill
        self.distill_steps = distill_steps

    def compress(self, model: Any, X: Optional[np.ndarray] = None,
                 y: Optional[np.ndarray] = None,
                 teacher: Optional[Any] = None) -> Dict[str, Any]:
        """Run the full compression pipeline."""
        results: Dict[str, Any] = {"steps": []}

        # 1. Prune
        if self.sparsity > 0:
            prune_result = Pruner.magnitude_prune(model, self.sparsity)
            results["steps"].append({"step": "prune", **prune_result})
            results["prune"] = prune_result

        # 2. Distill (if teacher provided)
        if self.distill and teacher is not None and X is not None and y is not None:
            distill_result = Distiller.distill(teacher, model, X, y,
                                                 n_steps=self.distill_steps)
            results["steps"].append({"step": "distill", "final_loss": distill_result["final_loss"]})
            results["distill"] = distill_result

        # 3. Quantize
        if self.quantize == "int8":
            quant_result = Quantizer.quantize_int8(model)
            results["steps"].append({"step": "quantize", **quant_result})
            results["quantize"] = quant_result
        elif self.quantize == "fp16":
            quant_result = Quantizer.quantize_fp16(model)
            results["steps"].append({"step": "quantize", **quant_result})

        # 4. Compute overall compression ratio
        total_ratio = 1.0
        if "prune" in results:
            total_ratio *= 1 / (1 - results["prune"].get("actual_sparsity", 0) + 0.01)
        if "quantize" in results:
            total_ratio *= results["quantize"].get("compression_ratio", 1.0)
        results["total_compression_ratio"] = total_ratio
        results["model"] = model
        return results


class CompressionReport:
    """Generate a report on compression results."""

    @staticmethod
    def generate(result: Dict[str, Any]) -> str:
        lines = ["Model Compression Report", "=" * 40]
        for step in result.get("steps", []):
            lines.append(f"\n{step['step'].upper()}:")
            for k, v in step.items():
                if k != "step":
                    lines.append(f"  {k}: {v}")
        lines.append(f"\nTotal compression ratio: {result.get('total_compression_ratio', 1.0):.2f}x")
        return "\n".join(lines)


# Need F for distillation
try:
    import torch.nn.functional as F
except ImportError:
    F = None


__all__ = [
    "Quantizer", "Pruner", "Distiller",
    "CompressionPipeline", "CompressionReport",
]
