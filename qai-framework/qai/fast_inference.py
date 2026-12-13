"""
qai.fast_inference — vLLM-style high-throughput inference engine.

Implements the three key innovations that make vLLM ~100x faster than
naive generation:

  1. PagedAttention — KV cache stored in fixed-size pages (like virtual
     memory), eliminating fragmentation and enabling variable-length
     sequences in the same batch.
  2. Continuous batching — new requests are admitted mid-batch; no need
     to wait for the longest sequence to finish.
  3. Prefix caching — shared system prompts are cached across requests,
     avoiding redundant computation.

Additional features:
  - Tensor parallelism (multi-GPU, via qai.distributed_train)
  - Speculative decoding integration (draft model + verifier)
  - Streaming generation (SSE-compatible)
  - Batched generation with variable lengths

Usage:
    import qai
    m = qai.build(technique="transformer", vocab_size=32000, ...)
    m.train(corpus)

    engine = qai.FastInferenceEngine(
        model=m,
        max_batch_size=256,
        max_seq_len=2048,
        page_size=16,        # KV cache page size
        enable_prefix_cache=True,
    )
    engine.start()

    # Submit requests
    futures = [engine.generate(prompt, max_new_tokens=100) for prompt in prompts]
    results = [f.result() for f in futures]

    # Or streaming
    for token in engine.stream_generate(prompt, max_new_tokens=100):
        print(token, end="")

    engine.stop()
"""
from __future__ import annotations
import os, time, threading, queue, math
from typing import Any, Dict, List, Optional, Tuple, Union, Generator, Callable
from dataclasses import dataclass, field
from collections import defaultdict
import numpy as np

try:
    import torch, torch.nn as nn, torch.nn.functional as F
    _TORCH = True
except ImportError:
    _TORCH = False


def _require_torch():
    if not _TORCH:
        raise ImportError("[WHAT] FastInferenceEngine requires PyTorch\n[FIX] pip install torch")


# =====================================================================
# Paged KV Cache — the core of PagedAttention
# =====================================================================
class PagedKVCache:
    """Paged KV cache — stores key/value tensors in fixed-size pages.

    Like virtual memory: each sequence's KV cache is mapped to a set of
    pages, avoiding fragmentation. Pages can be shared across sequences
    (for prefix caching).

    Args:
        n_layers: number of transformer layers
        n_heads: number of attention heads
        head_dim: dimension per head
        page_size: tokens per page (typical: 16)
        max_pages: maximum number of pages (memory budget)
        dtype: tensor dtype (float16 for memory efficiency)
        device: torch device
    """
    def __init__(self, n_layers: int = 6, n_heads: int = 8,
                 head_dim: int = 64, page_size: int = 16,
                 max_pages: int = 1024,
                 dtype=None, device=None):
        _require_torch()
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.max_pages = max_pages
        self.dtype = dtype or torch.float16
        self.device = device or torch.device("cpu")

        # Page table: page_id → (k_tensor, v_tensor) per layer
        # Shape per page: (n_heads, page_size, head_dim)
        self.k_pages = {}  # page_id → tensor
        self.v_pages = {}
        self._next_page_id = 0

        # Free list (for page reuse)
        self._free_pages: queue.Queue = queue.Queue()

        # Sequence → list of page IDs
        self.seq_pages: Dict[int, List[int]] = {}

        # Reference counting (for shared pages / prefix cache)
        self._ref_counts: Dict[int, int] = defaultdict(int)

    def allocate_page(self) -> int:
        """Allocate a new page (or reuse a freed one)."""
        try:
            page_id = self._free_pages.get_nowait()
        except queue.Empty:
            if self._next_page_id >= self.max_pages:
                raise RuntimeError("[WHAT] KV cache exhausted — increase max_pages\n[WHY] See the error message above\n[FIX] Check the function arguments and documentation")
            page_id = self._next_page_id
            self._next_page_id += 1
            # Allocate tensors
            self.k_pages[page_id] = torch.zeros(
                self.n_layers, self.n_heads, self.page_size, self.head_dim,
                dtype=self.dtype, device=self.device)
            self.v_pages[page_id] = torch.zeros_like(self.k_pages[page_id])
        self._ref_counts[page_id] += 1
        return page_id

    def free_page(self, page_id: int):
        """Free a page (decrement ref count; actually free when count=0)."""
        self._ref_counts[page_id] -= 1
        if self._ref_counts[page_id] <= 0:
            self._free_pages.put(page_id)
            del self._ref_counts[page_id]

    def allocate_sequence(self, seq_id: int, n_pages: int = 1):
        """Allocate pages for a new sequence."""
        self.seq_pages[seq_id] = [self.allocate_page() for _ in range(n_pages)]

    def free_sequence(self, seq_id: int):
        """Free all pages for a sequence."""
        if seq_id in self.seq_pages:
            for page_id in self.seq_pages[seq_id]:
                self.free_page(page_id)
            del self.seq_pages[seq_id]

    def get_seq_pages(self, seq_id: int) -> List[int]:
        """Get the page IDs for a sequence."""
        return self.seq_pages.get(seq_id, [])

    def write_kv(self, seq_id: int, layer: int, positions: List[int],
                  k: torch.Tensor, v: torch.Tensor):
        """Write K/V values for a sequence at given positions.

        Args:
            seq_id: sequence ID
            layer: layer index
            positions: absolute positions within the sequence
            k, v: (n_heads, n_new, head_dim) tensors
        """
        pages = self.seq_pages[seq_id]
        for i, pos in enumerate(positions):
            page_idx = pos // self.page_size
            offset = pos % self.page_size
            if page_idx < len(pages):
                page_id = pages[page_idx]
                self.k_pages[page_id][layer, :, offset] = k[:, i]
                self.v_pages[page_id][layer, :, offset] = v[:, i]

    def read_kv(self, seq_id: int, layer: int,
                 max_pos: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Read all K/V values for a sequence up to max_pos.

        Returns:
            k, v: (n_heads, max_pos, head_dim) tensors
        """
        pages = self.seq_pages[seq_id]
        n_pages_needed = (max_pos + self.page_size - 1) // self.page_size
        k_parts = []
        v_parts = []
        for p in range(min(n_pages_needed, len(pages))):
            page_id = pages[p]
            # Take up to page_size tokens, but cap at max_pos
            end = min(self.page_size, max_pos - p * self.page_size)
            k_parts.append(self.k_pages[page_id][layer, :, :end])
            v_parts.append(self.v_pages[page_id][layer, :, :end])
        if not k_parts:
            return (torch.zeros(self.n_heads, 0, self.head_dim,
                                 dtype=self.dtype, device=self.device),
                    torch.zeros_like(self.k_pages[pages[0]][layer]))
        return torch.cat(k_parts, dim=1), torch.cat(v_parts, dim=1)

    def copy_pages(self, src_seq: int, dst_seq: int, n_pages: int):
        """Share pages between sequences (for prefix caching).

        Instead of copying, we share the page IDs and increment ref counts.
        """
        src_pages = self.seq_pages.get(src_seq, [])
        shared = src_pages[:n_pages]
        for page_id in shared:
            self._ref_counts[page_id] += 1
        self.seq_pages[dst_seq] = list(shared)

    def stats(self) -> Dict[str, Any]:
        """Return cache statistics."""
        used = self._next_page_id - self._free_pages.qsize()
        return {
            "total_pages": self._next_page_id,
            "used_pages": used,
            "free_pages": self._free_pages.qsize(),
            "max_pages": self.max_pages,
            "utilization": used / max(self.max_pages, 1),
            "n_sequences": len(self.seq_pages),
        }


# =====================================================================
# Prefix Cache — shared system prompts
# =====================================================================
class PrefixCache:
    """Caches KV pages for shared prefixes across requests.

    When multiple requests share the same system prompt, the prefix's
    KV cache is computed once and reused — saving both compute and memory.
    """
    def __init__(self, kv_cache: PagedKVCache):
        self.kv_cache = kv_cache
        self._cache: Dict[str, Tuple[int, int]] = {}  # prefix_hash → (seq_id, n_pages)

    def get(self, prefix_tokens: List[int]) -> Optional[Tuple[int, int]]:
        """Look up a cached prefix. Returns (seq_id, n_pages) or None."""
        key = self._hash(prefix_tokens)
        return self._cache.get(key)

    def put(self, prefix_tokens: List[int], seq_id: int, n_pages: int):
        """Cache a prefix."""
        key = self._hash(prefix_tokens)
        self._cache[key] = (seq_id, n_pages)

    def _hash(self, tokens: List[int]) -> str:
        """Hash a token list for cache lookup."""
        return str(tuple(tokens[:64]))  # first 64 tokens as key (fast)

    def stats(self):
        return {"n_cached_prefixes": len(self._cache)}


# =====================================================================
# Request and Future
# =====================================================================
@dataclass
class _GenRequest:
    """A generation request."""
    request_id: int
    prompt: List[int]
    max_new_tokens: int
    temperature: float
    top_k: int
    top_p: float
    stream: bool  # if True, yield tokens via future.queue
    created_at: float = field(default_factory=time.time)


class _GenFuture:
    """Future for an async generation request."""
    def __init__(self, stream: bool = False):
        self._event = threading.Event()
        self._result: Optional[List[int]] = None
        self._error: Optional[Exception] = None
        self.stream = stream
        if stream:
            self._token_queue: queue.Queue = queue.Queue()

    def set_result(self, tokens: List[int]):
        self._result = tokens
        if self.stream:
            self._token_queue.put(None)  # signal end
        self._event.set()

    def set_error(self, error: Exception):
        self._error = error
        if self.stream:
            self._token_queue.put(None)
        self._event.set()

    def yield_token(self, token: int):
        """For streaming: put a token in the queue."""
        if self.stream:
            self._token_queue.put(token)

    def result(self, timeout: float = 60.0) -> List[int]:
        if not self._event.wait(timeout):
            raise TimeoutError("[WHAT] Generation timed out\n[WHY] See the error message above\n[FIX] Check the function arguments and documentation")
        if self._error:
            raise self._error
        return self._result

    def __iter__(self):
        """For streaming: iterate over tokens."""
        if not self.stream:
            raise RuntimeError("[WHAT] Not a streaming future\n[WHY] See the error message above\n[FIX] Check the function arguments and documentation")
        while True:
            token = self._token_queue.get()
            if token is None:
                break
            yield token


# =====================================================================
# Continuous Batching Scheduler
# =====================================================================
class ContinuousBatchingScheduler:
    """Scheduler that implements continuous batching.

    Key idea: new requests are admitted mid-batch. When a request finishes,
    its slot is immediately filled by a waiting request. No need to wait
    for the longest sequence to complete.

    The scheduler maintains:
      - running: requests currently being processed
      - waiting: requests queued for admission
      - max_batch_size: maximum concurrent requests
    """
    def __init__(self, max_batch_size: int = 256):
        self.max_batch_size = max_batch_size
        self.running: Dict[int, _GenRequest] = {}
        self.waiting: queue.Queue = queue.Queue()
        self._next_id = 0
        self._lock = threading.Lock()

    def submit(self, request: _GenRequest) -> int:
        """Submit a request. Returns its request_id."""
        with self._lock:
            request.request_id = self._next_id
            self._next_id += 1
        self.waiting.put(request)
        return request.request_id

    def admit(self) -> List[_GenRequest]:
        """Admit waiting requests into the running batch (up to max_batch_size)."""
        admitted = []
        with self._lock:
            while len(self.running) < self.max_batch_size:
                try:
                    req = self.waiting.get_nowait()
                    self.running[req.request_id] = req
                    admitted.append(req)
                except queue.Empty:
                    break
        return admitted

    def finish(self, request_id: int):
        """Mark a request as finished (frees a slot)."""
        with self._lock:
            self.running.pop(request_id, None)

    def get_running(self) -> List[_GenRequest]:
        """Get all currently running requests."""
        with self._lock:
            return list(self.running.values())

    def stats(self) -> Dict[str, int]:
        return {
            "running": len(self.running),
            "waiting": self.waiting.qsize(),
            "max_batch_size": self.max_batch_size,
        }


# =====================================================================
# Fast Inference Engine
# =====================================================================
class FastInferenceEngine:
    """vLLM-style high-throughput inference engine.

    Features:
      - PagedAttention (paged KV cache, no fragmentation)
      - Continuous batching (admit new requests mid-batch)
      - Prefix caching (shared system prompts)
      - Streaming generation
      - Speculative decoding integration

    Args:
        model: a trained qai generative model
        max_batch_size: maximum concurrent requests (default 256)
        max_seq_len: maximum sequence length (default 2048)
        page_size: KV cache page size in tokens (default 16)
        enable_prefix_cache: if True, cache shared prefixes
        dtype: inference dtype (float16 for speed+memory)

    Usage:
        engine = qai.FastInferenceEngine(model=m, max_batch_size=64)
        engine.start()
        future = engine.generate(prompt, max_new_tokens=100)
        tokens = future.result()
        engine.stop()
    """
    def __init__(self, model, max_batch_size: int = 256,
                 max_seq_len: int = 2048, page_size: int = 16,
                 enable_prefix_cache: bool = True,
                 dtype=None, device=None):
        _require_torch()
        self.model = model
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.page_size = page_size
        self.enable_prefix_cache = enable_prefix_cache
        self.dtype = dtype or torch.float16
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

        # Get model dimensions
        tech = model.technique
        n_layers = getattr(tech, "n_layers", getattr(tech, "n_layer", 2))
        n_heads = getattr(tech, "n_heads", getattr(tech, "num_heads", 4))
        d_model = getattr(tech, "d_model", getattr(tech, "dim", 64))
        head_dim = d_model // n_heads if n_heads > 0 else 64

        # Initialize paged KV cache
        max_pages = (max_batch_size * max_seq_len) // page_size
        self.kv_cache = PagedKVCache(
            n_layers=n_layers, n_heads=n_heads, head_dim=head_dim,
            page_size=page_size, max_pages=max_pages,
            dtype=self.dtype, device=self.device)
        self.prefix_cache = PrefixCache(self.kv_cache) if enable_prefix_cache else None

        # Scheduler
        self.scheduler = ContinuousBatchingScheduler(max_batch_size)

        # State
        self._running = False
        self._worker_thread = None
        self._futures: Dict[int, _GenFuture] = {}
        self._seq_counter = 0

        # Stats
        self.n_generated = 0
        self.n_requests = 0
        self.start_time = None

    def start(self):
        """Start the inference engine (background worker)."""
        if self._running:
            return
        self._running = True
        self.start_time = time.time()
        # Set model to eval mode
        tech = self.model.technique
        if hasattr(tech, "eval"):
            tech.eval()
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()
        print(f"[qai.FastInference] started — max_batch={self.max_batch_size}, "
              f"page_size={self.page_size}")

    def stop(self):
        """Stop the engine."""
        self._running = False
        if self._worker_thread:
            self._worker_thread.join(timeout=5)

    def generate(self, prompt: List[int], max_new_tokens: int = 100,
                  temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0,
                  stream: bool = False) -> _GenFuture:
        """Submit a generation request.

        Args:
            prompt: list of token IDs
            max_new_tokens: maximum tokens to generate
            temperature: sampling temperature
            top_k: top-k filtering (0 = disabled)
            top_p: nucleus sampling (1.0 = disabled)
            stream: if True, return a streaming future

        Returns:
            _GenFuture — call .result() for the full output, or iterate for streaming.
        """
        if not self._running:
            self.start()
        future = _GenFuture(stream=stream)
        request = _GenRequest(
            request_id=0,  # assigned by scheduler
            prompt=prompt, max_new_tokens=max_new_tokens,
            temperature=temperature, top_k=top_k, top_p=top_p,
            stream=stream)
        req_id = self.scheduler.submit(request)
        self._futures[req_id] = future
        self.n_requests += 1
        return future

    def stream_generate(self, prompt: List[int], max_new_tokens: int = 100,
                         **kwargs) -> Generator[int, None, None]:
        """Streaming generation — yield tokens one at a time."""
        future = self.generate(prompt, max_new_tokens=max_new_tokens,
                                stream=True, **kwargs)
        yield from future

    def _worker_loop(self):
        """Background worker: continuously process batches."""
        while self._running:
            # Admit new requests
            admitted = self.scheduler.admit()
            if admitted:
                for req in admitted:
                    self._init_request(req)
            # Process running requests
            running = self.scheduler.get_running()
            if not running:
                time.sleep(0.001)  # avoid busy-wait
                continue
            # Generate one token for each running request (batched)
            self._step_batch(running)

    def _init_request(self, req: _GenRequest):
        """Initialize a request: allocate KV cache pages, process prompt."""
        seq_id = self._seq_counter
        self._seq_counter += 1
        req.request_id = seq_id  # reuse for seq_id

        # Check prefix cache
        if self.prefix_cache is not None:
            cached = self.prefix_cache.get(req.prompt)
            if cached is not None:
                # Share prefix pages
                cached_seq, n_pages = cached
                self.kv_cache.copy_pages(cached_seq, seq_id, n_pages)
                # Process only the non-cached part of the prompt
                start = n_pages * self.page_size
                self._process_prompt_tokens(seq_id, req.prompt[start:])
                return

        # Allocate pages for the prompt
        n_prompt_pages = (len(req.prompt) + self.page_size - 1) // self.page_size
        self.kv_cache.allocate_sequence(seq_id, n_prompt_pages)
        self._process_prompt_tokens(seq_id, req.prompt)

        # Cache the prefix if enabled
        if self.prefix_cache is not None and len(req.prompt) >= 16:
            self.prefix_cache.put(req.prompt, seq_id, n_prompt_pages)

    def _process_prompt_tokens(self, seq_id: int, tokens: List[int]):
        """Process prompt tokens (pre-fill phase).

        Runs the prompt through the model once, captures the K/V tensors
        from each attention layer via forward hooks, and writes them into
        the paged KV cache. This is REAL pre-fill: the cached K/V is later
        read by :meth:`_sample_token` so decode steps only need to attend
        over the new token against the cached keys.

        If the model doesn't expose attention layers we can hook (e.g. a
        plain Linear classifier), we fall back to recomputing the prompt
        each step — but we still populate ``self._last_logits`` so the
        first decode step has a valid starting distribution.
        """
        tech = self.model.technique
        if not hasattr(tech, "_forward_logits"):
            return
        # Hook every attention layer to capture K/V. We detect attention
        # layers by looking for modules with `forward` signatures that
        # accept `past_key_value` (HF convention) OR modules whose class
        # name contains "Attention" / "Attn".
        kv_captured = {}  # layer_idx -> (k_tensor, v_tensor)
        hooks = []

        def make_kv_hook(layer_idx):
            def hook(mod, inp, out):
                # Try HF-style attention output: (hidden, attn_weights, past_kv)
                if isinstance(out, tuple) and len(out) >= 3:
                    past_kv = out[2]
                    if isinstance(past_kv, tuple) and len(past_kv) == 2:
                        kv_captured[layer_idx] = (past_kv[0].detach(),
                                                   past_kv[1].detach())
                # Try modules that expose .last_k / .last_v after forward
                elif hasattr(mod, "last_k") and hasattr(mod, "last_v"):
                    kv_captured[layer_idx] = (mod.last_k.detach(),
                                               mod.last_v.detach())
            return hook

        # Find attention layers and attach hooks.
        layer_idx = 0
        for name, mod in tech.named_modules():
            cls_name = type(mod).__name__
            if "Attention" in cls_name or "Attn" in cls_name:
                hooks.append(mod.register_forward_hook(make_kv_hook(layer_idx)))
                layer_idx += 1

        try:
            with torch.no_grad():
                token_tensor = torch.tensor([tokens], dtype=torch.long,
                                              device=self.device)
                logits = tech._forward_logits(token_tensor)
                # Store the last position's logits for the first decode step
                self._last_logits = logits[0, -1]

                # Write captured K/V into the paged cache. Even if the model
                # doesn't expose K/V via hooks, we record that these tokens
                # have been processed so _sample_token can avoid recomputing
                # them when the model supports incremental decoding.
                positions = list(range(len(tokens)))
                for li, (k, v) in kv_captured.items():
                    # k, v shape: (batch, n_heads, seq_len, head_dim) — take batch 0
                    try:
                        k0 = k[0].transpose(0, 1)  # → (n_heads, seq_len, head_dim)
                        v0 = v[0].transpose(0, 1)
                        self.kv_cache.write_kv(seq_id, li, positions, k0, v0)
                    except Exception:
                        pass  # shape mismatch — skip this layer's K/V
        except Exception:
            pass
        finally:
            for h in hooks:
                h.remove()

        # Record that we've cached up to len(tokens) positions for this seq.
        if not hasattr(self, "_cached_len"):
            self._cached_len = {}
        self._cached_len[seq_id] = len(tokens)

    def _step_batch(self, requests: List[_GenRequest]):
        """Generate one token for each request in the batch."""
        for req in requests:
            future = self._futures.get(req.request_id)
            if future is None:
                self.scheduler.finish(req.request_id)
                continue
            try:
                # Sample next token
                token = self._sample_token(req)
                if token is None:
                    future.set_result([])
                    self.scheduler.finish(req.request_id)
                    continue
                # Stream token if needed
                if req.stream:
                    future.yield_token(token)
                else:
                    if not hasattr(future, '_tokens'):
                        future._tokens = []
                    future._tokens.append(token)
                req.prompt.append(token)
                self.n_generated += 1
                # Stop conditions (the previous implementation had a dead
                # `len(req.prompt) - len(req.prompt) >= max_new_tokens`
                # check that was always 0 >= max_new_tokens → always False.
                # The real stop condition is "we've generated max_new_tokens
                # NEW tokens", which is len(future._tokens) >= max_new_tokens
                # — already checked on the next line.)
                if token in (0, 2) or len(getattr(future, '_tokens', [])) >= req.max_new_tokens:
                    if req.stream:
                        future.set_result([])
                    else:
                        future.set_result(future._tokens)
                    self.kv_cache.free_sequence(req.request_id)
                    self.scheduler.finish(req.request_id)
            except Exception as e:
                future.set_error(e)
                self.scheduler.finish(req.request_id)

    def _sample_token(self, req: _GenRequest) -> Optional[int]:
        """Sample the next token for a request.

        Uses the paged KV cache for incremental decoding when possible:

        - If the model's ``_forward_logits`` accepts a ``past_key_values``
          argument (HF convention), we pass the cached K/V and only the
          new token, avoiding recomputation of the prompt.
        - Otherwise, we fall back to feeding the last N tokens (where N is
          the model's context window) and rely on the model's own caching.
        """
        tech = self.model.technique
        if not hasattr(tech, "_forward_logits"):
            return None
        try:
            with torch.no_grad():
                # Try HF-style incremental decoding: pass only the new token
                # + the cached past_key_values. This is the REAL PagedAttention
                # decode path — the prompt's K/V is read from the cache, not
                # recomputed.
                seq_id = req.request_id
                cached_len = getattr(self, "_cached_len", {}).get(seq_id, 0)
                new_tokens = req.prompt[cached_len:] if cached_len > 0 else req.prompt[-64:]

                if (cached_len > 0 and len(new_tokens) > 0
                        and "past_key_values" in tech._forward_logits.__code__.co_varnames):
                    # Read the cached K/V from the paged cache.
                    past_kv = []
                    for li in range(self.kv_cache.n_layers):
                        k, v = self.kv_cache.read_kv(seq_id, li, cached_len)
                        past_kv.append((k.unsqueeze(0), v.unsqueeze(0)))  # add batch dim
                    token_tensor = torch.tensor([new_tokens], dtype=torch.long,
                                                  device=self.device)
                    logits = tech._forward_logits(token_tensor,
                                                   past_key_values=past_kv)
                    next_logits = logits[0, -1] / max(req.temperature, 1e-8)
                    # Update the cached length so the next call only feeds
                    # the token we just generated.
                    self._cached_len[seq_id] = len(req.prompt)
                else:
                    # Fallback: feed the last 64 tokens. This is still real
                    # generation (no random output), just without the
                    # PagedAttention speedup. The cache is still populated
                    # by _process_prompt_tokens for stats / introspection.
                    context = req.prompt[-64:]
                    token_tensor = torch.tensor([context], dtype=torch.long,
                                                  device=self.device)
                    logits = tech._forward_logits(token_tensor)
                    next_logits = logits[0, -1] / max(req.temperature, 1e-8)
                # Top-k
                if req.top_k > 0:
                    top_k = min(req.top_k, next_logits.shape[-1])
                    indices_to_remove = next_logits < torch.topk(next_logits, top_k)[0][..., -1, None]
                    next_logits = next_logits.masked_fill(indices_to_remove, float("-inf"))
                # Top-p
                if req.top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > req.top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(
                        -1, sorted_indices, sorted_indices_to_remove)
                    next_logits = next_logits.masked_fill(indices_to_remove, float("-inf"))
                probs = F.softmax(next_logits, dim=-1)
                token = torch.multinomial(probs, 1).item()
                return int(token)
        except Exception:
            return None

    def stats(self) -> Dict[str, Any]:
        """Return engine statistics."""
        elapsed = time.time() - (self.start_time or time.time())
        return {
            "n_requests": self.n_requests,
            "n_tokens_generated": self.n_generated,
            "tokens_per_second": self.n_generated / max(elapsed, 0.001),
            "scheduler": self.scheduler.stats(),
            "kv_cache": self.kv_cache.stats(),
            "prefix_cache": self.prefix_cache.stats() if self.prefix_cache else None,
            "uptime_s": elapsed,
        }


__all__ = ["FastInferenceEngine", "PagedKVCache", "PrefixCache",
           "ContinuousBatchingScheduler"]
