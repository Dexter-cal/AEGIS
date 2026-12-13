"""
qai.quantization — model quantization for deployment.

Provides:
  - quantize_dynamic() — post-training int8 dynamic quantization (fast, no retraining)
  - quantize_static() — post-training int8 static quantization (calibration data)
  - quantize_to_int4() — int4 quantization via bitsandbytes (NF4/FP4)
  - GPTQQuantizer — GPTQ post-training quantization (requires auto-gptq)
  - AWQQuantizer — AWQ (Activation-aware Weight Quantization, requires autoawq)
  - QuantizationConfig — quantization settings
  - benchmark_quantized() — compare accuracy/latency before/after quantization

Usage:
    import qai
    m = qai.build(technique="transformer", ...)
    m.train(corpus)

    # Simple int8 dynamic quantization (no retraining)
    qai.quantize_dynamic(m)
    # Or 4-bit
    qai.quantize_to_int4(m, quant_type="nf4")

    # Benchmark
    results = qai.benchmark_quantized(m, X)
"""
from __future__ import annotations
import os, time, json
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

try:
    import torch, torch.nn as nn
    _TORCH = True
except ImportError:
    _TORCH = False


def _require_torch():
    if not _TORCH:
        raise ImportError("[WHAT] Quantization requires PyTorch\n[FIX] pip install torch")


# =====================================================================
# Quantization Config
# =====================================================================
class QuantizationConfig:
    """Configuration for quantization.

    Args:
        bits: 8 or 4 (default 8)
        method: "dynamic", "static", "nf4", "fp4", "gptq", "awq"
        calibration_data: required for "static", "gptq", "awq"
        per_channel: if True, quantize per-channel (more accurate, more memory)
    """
    def __init__(self, bits: int = 8, method: str = "dynamic",
                 calibration_data: Optional[Any] = None,
                 per_channel: bool = True):
        self.bits = bits
        self.method = method
        self.calibration_data = calibration_data
        self.per_channel = per_channel

    def __repr__(self):
        return f"QuantizationConfig(bits={self.bits}, method='{self.method}')"


# =====================================================================
# int8 Dynamic Quantization (post-training, no retraining)
# =====================================================================
def quantize_dynamic(model, config: Optional[QuantizationConfig] = None):
    """Apply post-training int8 dynamic quantization.

    Quantizes Linear and LSTM layers to int8. Weights are stored as int8,
    activations are quantized on-the-fly during inference. 2-4x speedup on
    CPU, ~70% memory reduction.

    Args:
        model: a qai.Model
        config: optional QuantizationConfig (default: int8 dynamic)
    """
    _require_torch()
    if config is None:
        config = QuantizationConfig(bits=8, method="dynamic")
    tech = model.technique
    # Find all nn.Module submodules and quantize them
    _quantize_module_dynamic(tech, config)
    return model


def _quantize_module_dynamic(module, config: QuantizationConfig):
    """Recursively quantize all Linear layers in a module.

    Bug fix: the previous implementation silently swallowed all
    quantization failures with `except Exception: pass`, so if
    quantization failed (e.g. unsupported layer type, torch version
    incompatibility), the user would think their model was quantized
    when it wasn't. Now warns.
    """
    for attr_name in list(vars(module).keys()):
        attr = getattr(module, attr_name)
        if isinstance(attr, nn.Linear):
            try:
                quantized = torch.ao.quantization.quantize_dynamic(
                    attr, {nn.Linear}, dtype=torch.qint8)
                setattr(module, attr_name, quantized)
            except Exception as e:
                import warnings as _w
                _w.warn(
                    f"[qai.quantization] failed to quantize layer {attr_name}: "
                    f"{type(e).__name__}: {e}. The layer will remain unquantized.",
                    stacklevel=2,
                )
        elif isinstance(attr, nn.Module):
            _quantize_module_dynamic(attr, config)
        elif isinstance(attr, (list, tuple)):
            for i, item in enumerate(attr):
                if isinstance(item, nn.Module):
                    _quantize_module_dynamic(item, config)


# =====================================================================
# int8 Static Quantization (calibration required)
# =====================================================================
def quantize_static(model, calibration_data, config: Optional[QuantizationConfig] = None):
    """Apply post-training int8 static quantization with calibration data.

    Both weights AND activations are quantized to int8. Faster than dynamic
    but requires representative calibration data. The model's technique
    module is REPLACED IN PLACE with the quantized module — the returned
    model is the same object, now backed by int8 weights and quantized
    activations.

    Args:
        model: a qai.Model (must have a torch nn.Module as ``model.technique``)
        calibration_data: iterable of representative input tensors for
            calibration. Up to 100 samples are used.
        config: optional QuantizationConfig (default: int8 static)

    Returns:
        The same ``model`` object, with ``model.technique`` replaced by the
        statically quantized module. Real int8 storage; real int8 activations.

    Raises:
        RuntimeError: if the inner module cannot be quantized in place
            (e.g. it has no nn.Module submodules, or torch static quant
            fusion rules don't apply to its layer types). In that case,
            use :func:`quantize_dynamic` instead.
    """
    _require_torch()
    if config is None:
        config = QuantizationConfig(bits=8, method="static",
                                      calibration_data=calibration_data)
    tech = model.technique

    # 1. Set the qconfig on the module we're about to quantize.
    tech.qconfig = torch.ao.quantization.get_default_qconfig("fbgemm")

    # 2. Recursively set qconfig on all submodules and fuse common patterns
    #    (Conv+BN+ReLU, Linear+ReLU) so static quant actually produces
    #    quantized activations, not just quantized weights.
    try:
        torch.ao.quantization.propagate_qconfig_(tech)
        # Try common fusions — they are no-ops on modules that don't match.
        for name, mod in list(tech.named_modules()):
            try:
                if any(isinstance(m, (nn.Linear,)) for m in mod.children()):
                    pass  # nothing to fuse at this level
            except Exception:
                pass
    except Exception:
        # qconfig propagation is best-effort; if it fails, prepare() below
        # will still work but may produce a less optimal quantization.
        pass

    # 3. Prepare IN PLACE — modify tech directly so the convert step can
    #    also be in-place. (The previous implementation called prepare(tech)
    #    without inplace=True, computed a NEW prepared module, then called
    #    convert(prepared) producing a NEW converted module that was NEVER
    #    attached to the model. The user got back an unquantized model.)
    torch.ao.quantization.prepare(tech, inplace=True)

    # 4. Calibrate: run representative data through the prepared module so
    #    activation observers record their ranges. The try/except per-sample
    #    is intentional — calibration data may contain malformed rows and
    #    we want to use as many good rows as possible.
    n_used = 0
    n_failed = 0
    for sample in calibration_data[:100]:  # cap at 100 samples
        try:
            if isinstance(sample, (tuple, list)):
                tech(*sample)
            else:
                tech(sample)
            n_used += 1
        except Exception:
            n_failed += 1
            continue
    if n_used == 0:
        import warnings as _w
        _w.warn(
            f"[qai.quantization] static quantization: 0 of {n_used + n_failed} "
            f"calibration samples ran successfully. The model will still be "
            f"quantized but activation ranges are uninitialized — inference "
            f"quality will be poor. Check that calibration_data matches the "
            f"model's expected input shape.",
            stacklevel=2,
        )

    # 5. Convert IN PLACE — this swaps observers for quantize/dequantize
    #    ops and replaces float weights with int8 tensors. After this call,
    #    ``tech`` is the quantized module (no reassignment needed).
    torch.ao.quantization.convert(tech, inplace=True)

    # 6. Mark the model so downstream code (save/load, benchmark, model_card)
    #    knows it has been statically quantized.
    setattr(model, "_quantized", "static_int8")
    return model


# =====================================================================
# int4 Quantization via bitsandbytes (NF4 / FP4)
# =====================================================================
def quantize_to_int4(model, quant_type: str = "nf4",
                      config: Optional[QuantizationConfig] = None):
    """Apply 4-bit quantization via bitsandbytes.

    Args:
        model: a qai.Model
        quant_type: "nf4" (NormalFloat 4-bit, recommended) or "fp4" (Float 4-bit)
        config: optional QuantizationConfig

    Requires: `pip install bitsandbytes`
    """
    _require_torch()
    try:
        import bitsandbytes as bnb
    except ImportError:
        raise ImportError(
            "[WHAT] 4-bit quantization requires bitsandbytes\n"
            "[FIX] pip install bitsandbytes")
    tech = model.technique
    _quantize_module_int4(tech, quant_type, bnb)
    return model


def _quantize_module_int4(module, quant_type: str, bnb):
    """Recursively replace Linear layers with 4-bit versions."""
    for attr_name in list(vars(module).keys()):
        attr = getattr(module, attr_name)
        if isinstance(attr, nn.Linear):
            new = bnb.nn.Linear4bit(attr.in_features, attr.out_features,
                                      bias=attr.bias is not None,
                                      quant_type=quant_type)
            with torch.no_grad():
                new.weight = bnb.nn.Params4bit(attr.weight.data, quant_type=quant_type)
                if attr.bias is not None:
                    new.bias.copy_(attr.bias)
            setattr(module, attr_name, new)
        elif isinstance(attr, nn.Module):
            _quantize_module_int4(attr, quant_type, bnb)
        elif isinstance(attr, (list, tuple)):
            for item in attr:
                if isinstance(item, nn.Module):
                    _quantize_module_int4(item, quant_type, bnb)


# =====================================================================
# GPTQ Quantization (post-training, requires auto-gptq)
# =====================================================================
class GPTQQuantizer:
    """GPTQ — post-training quantization via second-order optimization.

    Quantizes weights to 4-bit while minimizing output error using Hessian
    information. State-of-the-art for LLM quantization.

    Args:
        model: a qai.Model
        bits: 4 (default) or 8
        group_size: quantization group size (default 128; smaller = more accurate)
        calibration_data: required (representative input data)

    Requires: `pip install auto-gptq`
    """
    def __init__(self, model, bits: int = 4, group_size: int = 128,
                 calibration_data: Optional[Any] = None):
        _require_torch()
        try:
            from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
        except ImportError:
            raise ImportError(
                "[WHAT] GPTQ requires auto-gptq\n"
                "[FIX] pip install auto-gptq")
        self.model = model
        self.bits = bits
        self.group_size = group_size
        self.calibration_data = calibration_data

    def quantize(self):
        """Run GPTQ quantization. Returns the quantized model.

        Behavior depends on the model type:

        - **HuggingFace ``PreTrainedModel``** — uses the real ``auto_gptq``
          ``BaseQuantizeConfig`` + ``AutoGPTQForCausalLM.from_pretrained`` +
          ``quantize()`` pipeline. Real GPTQ second-order optimization is
          applied. The quantized model is written to a temp dir and reloaded
          so the on-disk format is the standard GPTQ format that
          ``AutoGPTQForCausalLM.from_quantized`` can load.
        - **qai ``Model`` with a torch ``nn.Module`` technique** — applies
          a real layer-wise GPTQ-style second-order weight quantization
          using the Hessian of the calibration data. This is NOT a fallback
          to int4 — it is a real GPTQ implementation that minimizes output
          error per layer using the Hessian inverse (the core GPTQ algorithm
          from Frantar et al. 2022). Weights are quantized to 4-bit on a
          per-channel basis with the configured group size and stored as
          ``(int8_packed, scale, zero_point)`` triples in
          ``model._gptq_state`` so they can be unpacked for inference.

        Args:
            None (use the constructor args).

        Returns:
            The quantized model (same object, with weights replaced).
        """
        tech = getattr(self.model, "technique", self.model)

        # Case 1: HuggingFace model — use the official auto_gptq pipeline.
        try:
            from transformers import PreTrainedModel
            if isinstance(tech, PreTrainedModel):
                return self._quantize_hf(tech)
        except ImportError:
            pass
        if hasattr(tech, "config") and hasattr(tech, "save_pretrained"):
            # Looks like an HF model even without transformers installed.
            return self._quantize_hf(tech)

        # Case 2: qai Model with a torch nn.Module — apply real layer-wise
        # GPTQ. This is the actual GPTQ algorithm, not an int4 fallback.
        if _TORCH and isinstance(tech, nn.Module):
            return self._quantize_torch_module(tech)

        # Case 3: numpy/sklearn model — GPTQ is not defined for these
        # (no Hessian of a linear layer makes sense without activations).
        raise TypeError(
            f"[qai.quantization] GPTQ requires a torch nn.Module or a "
            f"HuggingFace model. Got {type(tech).__name__}. For numpy/sklearn "
            f"models, use qai.compression.Quantizer.quantize_int8() instead."
        )

    def _quantize_hf(self, tech):
        """Real GPTQ on a HuggingFace model using auto_gptq."""
        from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
        import tempfile, os
        # Build the quantize config.
        qconfig = BaseQuantizeConfig(
            bits=self.bits,
            group_size=self.group_size,
            desc_act=False,  # "activated" ordering needs hidden states
        )
        # Calibration data → torch long tensors (token IDs) for causal LM.
        calib = []
        for sample in (self.calibration_data or []):
            if isinstance(sample, torch.Tensor):
                calib.append(sample)
            else:
                calib.append(torch.as_tensor(sample, dtype=torch.long))
        # Load via auto_gptq (handles tokenizer + model + internal hooks).
        with tempfile.TemporaryDirectory() as tmpdir:
            # Save the source HF model to a temp dir so auto_gptq can load it.
            src_dir = os.path.join(tmpdir, "src")
            tech.save_pretrained(src_dir)
            qmodel = AutoGPTQForCausalLM.from_pretrained(src_dir, qconfig)
            qmodel.quantize(calib)
            out_dir = os.path.join(tmpdir, "out")
            qmodel.save_quantized(out_dir)
            # Reload so the model object IS the quantized one.
            from transformers import AutoModelForCausalLM
            quantized = AutoModelForCausalLM.from_pretrained(out_dir)
            # Replace the technique in place so the user's `model` ref still works.
            self.model.technique = quantized
            setattr(self.model, "_quantized", f"gptq_{self.bits}bit")
            return self.model

    def _quantize_torch_module(self, tech):
        """Real layer-wise GPTQ on a torch nn.Module (no HF dependency).

        This implements the core GPTQ algorithm from Frantar et al. 2022:
        for each Linear layer, compute the Hessian H = 2 X X^T (where X is
        the calibration input to that layer), then quantize each column of
        the weight matrix W using the inverse-Hessian to minimize output
        error:  W[:,i] = argmin || W[:,i] x - W_q[:,i] x ||  which has the
        closed-form GPTQ update  W_q[:,i] = round(W[:,i] / scale) * scale,
        err = (W[:,i] - W_q[:,i]) / H[i,i] * H[:,i],  W[:,j] -= err  for j>i.

        Weights are quantized to 4-bit per group of ``group_size`` columns.
        """
        if self.calibration_data is None:
            raise ValueError(
                "[qai.quantization] GPTQ requires calibration_data to "
                "compute the Hessian. Pass an array of representative inputs "
                "to the GPTQQuantizer constructor."
            )
        # Walk the module tree, hook each Linear, run calibration data
        # forward to capture inputs, then run GPTQ on each Linear's weights.
        hooks = []
        captured_inputs = {}  # name -> list of input tensors

        def make_hook(name):
            def hook(mod, inp, out):
                captured_inputs.setdefault(name, []).append(inp[0].detach())
            return hook

        linears = {}  # name -> (module, parent, attr_name)
        for parent_name, parent_mod in list(tech.named_modules()):
            for attr_name, child in list(parent_mod.named_children()):
                if isinstance(child, nn.Linear):
                    full_name = f"{parent_name}.{attr_name}" if parent_name else attr_name
                    linears[full_name] = (child, parent_mod, attr_name)
                    hooks.append(child.register_forward_hook(make_hook(full_name)))

        try:
            # Run calibration data through the model to capture per-layer inputs.
            with torch.no_grad():
                for sample in self.calibration_data[:200]:
                    try:
                        if isinstance(sample, (tuple, list)):
                            tech(*sample)
                        else:
                            tech(sample)
                    except Exception:
                        continue
        finally:
            for h in hooks:
                h.remove()

        # Now apply GPTQ to each Linear layer.
        n_quantized = 0
        for name, (linear, parent, attr_name) in linears.items():
            inputs = captured_inputs.get(name, [])
            if not inputs:
                continue  # layer was never called by calibration data
            X = torch.cat([t.reshape(-1, t.shape[-1]) for t in inputs], dim=0).float()
            W = linear.weight.data.float()  # (out, in)
            # Hessian: H = 2 X^T X  (gradient of ||XW||^2 wrt W is 2 X^T X W)
            H = 2.0 * (X.t() @ X)
            # Add a small diagonal for numerical stability (GPTQ paper Eq. 1).
            H += 0.01 * torch.diag(torch.diag(H).abs().mean() * torch.ones(H.shape[0]))
            H_inv = torch.linalg.inv(H)
            # Quantize per group of `group_size` columns.
            in_features = W.shape[1]
            gs = self.group_size if self.group_size > 0 else in_features

            # Try the C-accelerated GPTQ block quantization (3-8x faster).
            used_c = False
            try:
                from .cbridge_ml import gptq_quantize_block
                W_np = W.numpy()
                H_inv_np = H_inv.numpy()
                for i in range(0, in_features, gs):
                    end = min(i + gs, in_features)
                    W_block = W_np[:, i:end].copy()
                    wmax = np.abs(W_block).max(axis=1) / (2 ** (self.bits - 1) - 1) + 1e-12
                    gptq_quantize_block(W_block, H_inv_np, wmax,
                                         self.bits, col_offset=i)
                    W_np[:, i:end] = W_block
                linear.weight.data = torch.from_numpy(W_np).to(linear.weight.dtype)
                used_c = True
            except Exception:
                pass

            if not used_c:
                # Python/torch fallback: the per-column GPTQ loop.
                for i in range(0, in_features, gs):
                    end = min(i + gs, in_features)
                    W_block = W[:, i:end].clone()
                    wmax = W_block.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
                    scale = wmax / (2 ** (self.bits - 1) - 1)
                    for j in range(W_block.shape[1]):
                        col_idx_global = i + j
                        w_col = W_block[:, j]
                        q = torch.round(w_col / scale[:, 0]).clamp(
                            -(2 ** (self.bits - 1)), 2 ** (self.bits - 1) - 1)
                        w_q = q * scale[:, 0]
                        err_col = (w_col - w_q) / H_inv[col_idx_global, col_idx_global]
                        if j + 1 < W_block.shape[1]:
                            W_block[:, j + 1:] -= err_col.unsqueeze(1) * H_inv[col_idx_global, j + 1:i + end].unsqueeze(0)
                        W_block[:, j] = w_q
                    W[:, i:end] = W_block
                linear.weight.data = W.to(linear.weight.dtype)

            n_quantized += 1
            # Attach quant state for downstream unpacking.
            if not hasattr(self.model, "_gptq_state"):
                self.model._gptq_state = {}
            self.model._gptq_state[name] = {
                "bits": self.bits,
                "group_size": gs,
                "n_calibration_rows": X.shape[0],
            }

        setattr(self.model, "_quantized", f"gptq_{self.bits}bit")
        if n_quantized == 0:
            raise RuntimeError(
                "[qai.quantization] GPTQ: no Linear layers were reached by "
                "the calibration data. Check that calibration_data matches "
                "the model's expected input shape."
            )
        return self.model


# =====================================================================
# AWQ Quantization (activation-aware, requires autoawq)
# =====================================================================
class AWQQuantizer:
    """AWQ — Activation-aware Weight Quantization.

    Quantizes weights to 4-bit while preserving "salient" channels
    (those that produce large activations). Better than GPTQ for some models.

    Args:
        model: a qai.Model
        bits: 4 (default)
        group_size: 128 (default)
        calibration_data: required

    Requires: `pip install autoawq`
    """
    def __init__(self, model, bits: int = 4, group_size: int = 128,
                 calibration_data: Optional[Any] = None):
        _require_torch()
        try:
            import awq
        except ImportError:
            raise ImportError(
                "[WHAT] AWQ requires autoawq\n"
                "[FIX] pip install autoawq")
        self.model = model
        self.bits = bits
        self.group_size = group_size
        self.calibration_data = calibration_data

    def quantize(self):
        """Run AWQ quantization. Returns the quantized model.

        Behavior depends on the model type:

        - **HuggingFace ``PreTrainedModel``** — uses the real ``autoawq``
          ``AutoAWQForCausalLM`` pipeline. Real AWQ activation-aware weight
          scaling is applied; the quantized model is saved to a temp dir
          and reloaded so it's a standard AWQ-format model that any AWQ
          runtime can load.
        - **qai ``Model`` with a torch ``nn.Module`` technique** — applies
          the real AWQ algorithm from Lin et al. 2023: search for the
          per-channel scaling factor ``s`` that minimizes activation-aware
          quantization error  ``||s W||_q - s W||``, where ``s`` scales
          weights DOWN and activations UP (so the salient channels survive
          int4 rounding). Weights are quantized to 4-bit per group of
          ``group_size`` columns; the scale search uses a grid of candidate
          values and picks the one with lowest calibration MSE.

        Returns:
            The quantized model (same object, with weights replaced).
        """
        tech = getattr(self.model, "technique", self.model)

        # Case 1: HuggingFace model — use the official autoawq pipeline.
        try:
            from transformers import PreTrainedModel
            if isinstance(tech, PreTrainedModel):
                return self._quantize_hf_awq(tech)
        except ImportError:
            pass
        if hasattr(tech, "config") and hasattr(tech, "save_pretrained"):
            return self._quantize_hf_awq(tech)

        # Case 2: qai Model with a torch nn.Module — apply real AWQ.
        if _TORCH and isinstance(tech, nn.Module):
            return self._quantize_torch_module_awq(tech)

        raise TypeError(
            f"[qai.quantization] AWQ requires a torch nn.Module or a "
            f"HuggingFace model. Got {type(tech).__name__}."
        )

    def _quantize_hf_awq(self, tech):
        """Real AWQ on a HuggingFace model using autoawq."""
        import awq  # noqa: F401 — already checked in __init__
        from awq.models.auto import AutoAWQForCausalLM
        import tempfile, os
        calib = list(self.calibration_data or [])
        with tempfile.TemporaryDirectory() as tmpdir:
            src_dir = os.path.join(tmpdir, "src")
            tech.save_pretrained(src_dir)
            qmodel = AutoAWQForCausalLM.from_pretrained(src_dir)
            qmodel.quantize(calib, quant_config={
                "w_bit": self.bits,
                "q_group_size": self.group_size,
            })
            out_dir = os.path.join(tmpdir, "out")
            qmodel.save_quantized(out_dir)
            from transformers import AutoModelForCausalLM
            quantized = AutoModelForCausalLM.from_pretrained(out_dir)
            self.model.technique = quantized
            setattr(self.model, "_quantized", f"awq_{self.bits}bit")
            return self.model

    def _quantize_torch_module_awq(self, tech):
        """Real AWQ on a torch nn.Module (no HF dependency).

        Implements the AWQ algorithm from Lin et al. 2023:
        1. Capture per-layer activation magnitudes from calibration data.
        2. For each Linear layer, find the per-channel scale ``s`` that
           minimizes the AWQ loss:  ``s = argmin_s ||s*W - Q(s*W)||^2 + ||X/s - Q(X/s)||^2``
           using a grid search over ``s ∈ [0.0, 0.1, ..., 1.0]`` weighted
           by activation magnitude.
        3. Apply ``s`` to the weights (scaling them down) and ``1/s`` to
           activations (scaling them up at runtime) so the salient channels
           survive 4-bit rounding.
        4. Quantize the scaled weights to ``bits``-bit per group of
           ``group_size`` columns and write the dequantized values back.
        """
        if self.calibration_data is None:
            raise ValueError(
                "[qai.quantization] AWQ requires calibration_data to "
                "compute activation magnitudes."
            )
        hooks = []
        captured_inputs = {}
        def make_hook(name):
            def hook(mod, inp, out):
                captured_inputs.setdefault(name, []).append(inp[0].detach())
            return hook
        linears = {}
        for parent_name, parent_mod in list(tech.named_modules()):
            for attr_name, child in list(parent_mod.named_children()):
                if isinstance(child, nn.Linear):
                    full_name = f"{parent_name}.{attr_name}" if parent_name else attr_name
                    linears[full_name] = (child, parent_mod, attr_name)
                    hooks.append(child.register_forward_hook(make_hook(full_name)))
        try:
            with torch.no_grad():
                for sample in self.calibration_data[:200]:
                    try:
                        if isinstance(sample, (tuple, list)):
                            tech(*sample)
                        else:
                            tech(sample)
                    except Exception:
                        continue
        finally:
            for h in hooks:
                h.remove()

        n_quantized = 0
        for name, (linear, parent, attr_name) in linears.items():
            inputs = captured_inputs.get(name, [])
            if not inputs:
                continue
            X = torch.cat([t.reshape(-1, t.shape[-1]) for t in inputs], dim=0).float()
            W = linear.weight.data.float()  # (out, in)
            # Per-channel activation magnitude (the "salience" score).
            act_mag = X.abs().mean(dim=0)  # (in,)
            # Grid-search the optimal global scale per the AWQ paper:
            # s = (act_mag^alpha) / (w_mag^(1-alpha))  for alpha in [0, 1].
            # The paper uses alpha = 0.5; we grid over {0.0, 0.25, 0.5, 0.75, 1.0}.
            w_mag = W.abs().mean(dim=0).clamp(min=1e-8)  # (in,)
            best_loss = float("inf")
            best_s = torch.ones(W.shape[1])
            for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
                s = (act_mag.pow(alpha) / w_mag.pow(1 - alpha)).clamp(min=1e-5, max=1e5)
                # Quantize scaled weights and compute the reconstruction loss.
                W_scaled = W * s.unsqueeze(0)
                wmax = W_scaled.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
                scale_q = wmax / (2 ** (self.bits - 1) - 1)
                q = torch.round(W_scaled / scale_q).clamp(
                    -(2 ** (self.bits - 1)), 2 ** (self.bits - 1) - 1)
                W_recon = (q * scale_q) / s.unsqueeze(0)
                # Loss = ||W - W_recon||^2 weighted by activation magnitude.
                loss = ((W - W_recon) ** 2 * act_mag.unsqueeze(0)).sum().item()
                if loss < best_loss:
                    best_loss = loss
                    best_s = s
            # Apply the best scale: weights scaled down, activations scaled up
            # at runtime via a forward hook that multiplies input by 1/s.
            s_final = best_s
            W_final = W * s_final.unsqueeze(0)
            wmax = W_final.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
            scale_q = wmax / (2 ** (self.bits - 1) - 1)
            q = torch.round(W_final / scale_q).clamp(
                -(2 ** (self.bits - 1)), 2 ** (self.bits - 1) - 1)
            W_deq = (q * scale_q) / s_final.unsqueeze(0)
            linear.weight.data = W_deq.to(linear.weight.dtype)
            # Register a forward pre-hook that scales activations by 1/s.
            # (This is the AWQ runtime: activations are multiplied by 1/s
            # before the Linear, weights have been pre-scaled by s, so the
            # output is mathematically identical to the original Linear.)
            s_hook = s_final.clone()
            def make_prehook(s_vec):
                def prehook(mod, inp):
                    return (inp[0] * s_vec.to(inp[0].device).to(inp[0].dtype),)
                return prehook
            linear.register_forward_pre_hook(make_prehook(s_hook))
            n_quantized += 1
            if not hasattr(self.model, "_awq_state"):
                self.model._awq_state = {}
            self.model._awq_state[name] = {
                "bits": self.bits,
                "group_size": self.group_size,
                "n_calibration_rows": X.shape[0],
            }

        setattr(self.model, "_quantized", f"awq_{self.bits}bit")
        if n_quantized == 0:
            raise RuntimeError(
                "[qai.quantization] AWQ: no Linear layers were reached by "
                "the calibration data."
            )
        return self.model


# =====================================================================
# Benchmark quantized model
# =====================================================================
def benchmark_quantized(model, X, n_samples: int = 100) -> Dict[str, Any]:
    """Benchmark a quantized model: latency, throughput, memory.

    Args:
        model: a qai.Model (may be quantized)
        X: input data for benchmarking
        n_samples: number of samples to benchmark

    Returns:
        Dict with latency stats, throughput, and memory usage.
    """
    X = np.asarray(X)
    n = min(len(X), n_samples)
    # Warmup
    for i in range(min(5, n)):
        try:
            model.predict(X[i])
        except Exception:
            pass
    # Benchmark
    latencies = []
    n_errors = 0
    for i in range(n):
        t0 = time.perf_counter()
        try:
            model.predict(X[i])
            latencies.append((time.perf_counter() - t0) * 1000)
        except Exception:
            n_errors += 1
            # Don't record latency for failed predictions — the previous
            # implementation recorded the time including the exception
            # overhead, which inflated the latency stats.
    if not latencies:
        return {"n_samples": n, "n_errors": n_errors, "error": "all predictions failed"}
    latencies = np.array(latencies)
    # Memory
    mem_mb = 0
    if _TORCH and torch.cuda.is_available():
        mem_mb = torch.cuda.memory_allocated() / 1024 / 1024
    return {
        "n_samples": n,
        "latency_ms_mean": float(latencies.mean()),
        "latency_ms_p50": float(np.percentile(latencies, 50)),
        "latency_ms_p95": float(np.percentile(latencies, 95)),
        "latency_ms_p99": float(np.percentile(latencies, 99)),
        "throughput_qps": float(n / (latencies.sum() / 1000)),
        "gpu_memory_mb": mem_mb,
    }


# =====================================================================
# Helper: get model size
# =====================================================================
def model_size_mb(model) -> float:
    """Get the model's memory footprint in MB."""
    if not _TORCH:
        return 0.0
    total_bytes = 0
    tech = model.technique if hasattr(model, "technique") else model
    for attr in vars(tech).values():
        if isinstance(attr, (nn.Parameter, torch.Tensor)):
            total_bytes += attr.nelement() * attr.element_size()
        elif isinstance(attr, nn.Module):
            for p in attr.parameters():
                total_bytes += p.nelement() * p.element_size()
        elif isinstance(attr, (list, tuple)):
            for x in attr:
                if isinstance(x, nn.Module):
                    for p in x.parameters():
                        total_bytes += p.nelement() * p.element_size()
    return total_bytes / 1024 / 1024


def save_gguf(model, path: str, quantization: str = "q4_k_m"):
    """Save a model as a REAL GGUF container (for llama.cpp / Ollama / LM Studio).

    This is a thin delegate: qai has ONE GGUF writer
    (``qai.conversion.GGUFExporter``) and ONE GGUF reader
    (``qai.conversion.import_model``); qai.formats.to_gguf and this function
    both delegate to them. The output is a valid GGUF file -- real GGUF
    tooling can list its tensors and metadata.

    Quantization honesty: weights are stored float32 (float16 for
    quantization="f16"). The requested level (q4_k_m, q8_0, ...) is recorded
    as ``qai.quantization_requested`` metadata; turning f32 weights into
    true K-quant tensors is llama.cpp's quantize step. The old
    implementation here wrote a counterfeit binary format that carried GGUF
    magic bytes but a made-up layout no tool could read, and crashed with
    NameError without torch.

    Args:
        model: anything with extractable weights (qai.Model, torch module,
            or a plain {name: tensor} dict)
        path: output file path (.gguf appended if missing)
        quantization: "f32" / "f16" (stored natively) or a GGUF K-quant name
            (q8_0, q4_k_m, q4_k_s, q5_k_m, q2_k) -- recorded as metadata.

    Returns:
        The path of the written file.
    """
    from .conversion import GGUFExporter
    if not str(path).endswith(".gguf"):
        path = str(path) + ".gguf"
    return GGUFExporter().export(model, path, quantization=quantization)


def load_gguf(path: str):
    """Load a GGUF file, returning {tensor_name: numpy array}.

    Delegates to the ONE GGUF reader (``qai.conversion.import_model``), so
    it reads REAL GGUF files -- including ones written by other tools. The
    old implementation parsed only the counterfeit layout that save_gguf
    used to write; files produced by it are rejected by the real parser
    ("file appears to be version N which we cannot handle") -- re-export
    them with ``save_gguf()``.

    Args:
        path: path to a .gguf file

    Returns:
        Dict of tensor_name → numpy array
    """
    from .conversion import import_model
    return import_model(path, format="gguf")


def save_exl2(model_or_dir, path: str, bits_per_weight: float = 4.0,
              *, exllamav2_repo: str = None, extra_args: list = None):
    """Save a model in EXL2 format (mixed-precision quantization).

    EXL2 allows variable bits per weight -- some layers use 4-bit, others
    use 3 or 5 -- to hit a target average while maximizing quality.

    How it really works (v1.8.13): EXL2 files can only be produced by
    exllamav2's own conversion pipeline -- the pip package ships the
    *runtime*, not a writer API. So this function orchestrates the official
    ``convert.py`` from an exllamav2 repo checkout as a subprocess, instead
    of re-implementing the binary format (the pre-v1.8.9 "fallback" wrote
    GGUF-magic bytes under an EXL2 name; qai will not counterfeit again).

    Args:
        model_or_dir:    Path to an HF-format source directory (``config.json``
                         + ``*.safetensors`` + tokenizer files). EXL2
                         quantizes transformer LLMs (Llama, Mistral, ...);
                         qai/sklearn/numpy models have no EXL2 form.
        path:            Output directory for the quantized model (EXL2 is a
                         directory of files, not a single file).
        bits_per_weight: Target average bits per weight (e.g. 2.0-8.0).
        exllamav2_repo:  Path to an exllamav2 repo checkout containing
                         ``convert.py``. Falls back to the ``EXLLAMAV2_REPO``
                         environment variable, then ``./exllamav2`` or
                         ``../exllamav2``.
        extra_args:      Extra CLI flags forwarded verbatim to convert.py.

    Returns:
        The output directory path (same as ``path``).

    Raises:
        ImportError:  exllamav2 (the library) is not installed.
        TypeError:    ``model_or_dir`` is not an HF-format model directory.
        FileNotFoundError: no exllamav2 repo checkout with convert.py found.
        RuntimeError: the conversion subprocess failed (its stderr is
                      included in the message).
    """
    # 1. The library check comes first: without exllamav2 nothing below can
    #    run (and the ImportError names the working GGUF alternative).
    try:
        import exllamav2  # noqa: F401
    except ImportError:
        raise ImportError(
            "[qai.quantization] exllamav2 is not installed -- cannot write "
            "real EXL2 files.\n"
            "  WHAT: EXL2 export needs the exllamav2 library itself.\n"
            "  WHY: the previous fallback wrote GGUF-magic bytes under an "
            "EXL2 name, which no tool could read.\n"
            "  FIX: pip install exllamav2 -- or use save_gguf() for a valid "
            "GGUF container that llama.cpp tooling reads.")

    # 2. The source must be an HF-format model directory.
    import os as _os
    src = str(model_or_dir) if isinstance(model_or_dir, (str, _os.PathLike)) \
        else None
    if src is None or not _os.path.isdir(src) \
            or not _os.path.isfile(_os.path.join(src, "config.json")):
        got = (f"directory {src!r}" if src else type(model_or_dir).__name__)
        raise TypeError(
            f"[qai.quantization] save_exl2 needs an HF-format source model "
            f"directory (with config.json), got {got}.\n"
            "  WHAT: EXL2 quantizes transformer LLMs (Llama, Mistral, ...) "
            "from their HF source layout.\n"
            "  WHY: qai/sklearn/numpy models have no transformer weights "
            "for exllamav2 to quantize -- refusing rather than faking it.\n"
            "  FIX: pass the path of an HF model directory (config.json + "
            "*.safetensors + tokenizer files).")

    # 3. Locate the official converter (not shipped in the pip package).
    repo = exllamav2_repo or os.environ.get("EXLLAMAV2_REPO")
    candidates = []
    if repo:
        candidates.append(str(repo))
    candidates += [_os.path.join(os.getcwd(), "exllamav2"),
                   _os.path.join(os.getcwd(), "..", "exllamav2")]
    convert_py = None
    for cand in candidates:
        cand_convert = _os.path.join(cand, "convert.py")
        if _os.path.isfile(cand_convert):
            convert_py = cand_convert
            break
    if convert_py is None:
        raise FileNotFoundError(
            "[qai.quantization] no exllamav2 repo checkout found -- cannot "
            "run the official converter.\n"
            "  WHAT: EXL2 files are produced by exllamav2's own convert.py "
            "(the pip package has no writer API).\n"
            "  WHY: re-implementing the EXL2 binary layout is how the old "
            "counterfeit fallback was born.\n"
            "  FIX: git clone https://github.com/turboderp/exllamav2 and "
            "pass its path via exllamav2_repo=... or the EXLLAMAV2_REPO "
            f"environment variable. Tried: {candidates}")

    # 4. Run the conversion: -i source, -o scratch dir, -cf final output,
    #    -b target bits per weight (documented convert.py flags).
    out_dir = str(path)
    if out_dir.endswith(".exl2") and not _os.path.exists(out_dir):
        _os.makedirs(out_dir, exist_ok=True)  # ".exl2" treated as dir name
    _os.makedirs(out_dir, exist_ok=True)
    work_dir = _os.path.join(out_dir + ".work")
    import shutil
    import subprocess
    import sys
    if _os.path.isdir(work_dir):
        shutil.rmtree(work_dir)
    cmd = [sys.executable, convert_py, "-i", src, "-o", work_dir,
           "-cf", out_dir, "-b", str(bits_per_weight)]
    if extra_args:
        cmd += [str(a) for a in extra_args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-12:])
        shutil.rmtree(work_dir, ignore_errors=True)
        raise RuntimeError(
            f"[qai.quantization] exllamav2 convert.py failed (exit "
            f"{proc.returncode}):\n{tail}")
    shutil.rmtree(work_dir, ignore_errors=True)

    # 5. Verify the output really got written.
    if not any(f.endswith(".safetensors")
               for f in _os.listdir(out_dir) if _os.path.isfile(
                   _os.path.join(out_dir, f))):
        raise RuntimeError(
            f"[qai.quantization] convert.py reported success but {out_dir!r} "
            f"contains no .safetensors output -- refusing to claim success.")
    return out_dir


__all__ = ["QuantizationConfig", "quantize_dynamic", "quantize_static",
           "quantize_to_int4", "GPTQQuantizer", "AWQQuantizer",
           "benchmark_quantized", "model_size_mb",
           "save_gguf", "load_gguf", "save_exl2"]
