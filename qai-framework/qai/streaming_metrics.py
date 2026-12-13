"""
qai.streaming_metrics — real-time inference metrics via SSE.

Provides a live metrics feed (latency, throughput, error rate) from
ProductionServer that can be consumed by a browser dashboard.

Usage:
    import qai
    server = qai.ProductionServer(model=m, port=8000)
    server.enable_streaming_metrics()  # adds /metrics/stream endpoint
    server.start()
"""
from __future__ import annotations
import time, json, threading
from collections import deque
from typing import Any, Callable, Dict, List, Optional
import numpy as np


class StreamingMetricsCollector:
    """Collects real-time inference metrics and provides an SSE stream.

    Tracks:
      - Per-request latency (rolling window)
      - Throughput (requests per second)
      - Error rate (failed / total)
      - P50/P95/P99 latency

    Usage:
        collector = StreamingMetricsCollector(window_size=1000)
        collector.record(latency_ms=5.2, success=True)
        for event in collector.sse_stream():
            print(event)  # "data: {...}\\n\\n"
    """

    def __init__(self, window_size: int = 1000, update_interval_s: float = 1.0):
        self.window_size = window_size
        self.update_interval = update_interval_s
        self._latencies: deque = deque(maxlen=window_size)
        self._errors: deque = deque(maxlen=window_size)
        self._timestamps: deque = deque(maxlen=window_size)
        self._lock = threading.Lock()
        self._subscribers: List[threading.Event] = []
        self._start_time = time.time()

    def record(self, latency_ms: float, success: bool = True):
        """Record a single inference request."""
        with self._lock:
            now = time.time()
            self._latencies.append(latency_ms)
            self._errors.append(0 if success else 1)
            self._timestamps.append(now)

    def stats(self) -> Dict[str, Any]:
        """Current metrics snapshot."""
        with self._lock:
            n = len(self._latencies)
            if n == 0:
                return {"n_requests": 0, "uptime_s": time.time() - self._start_time}

            latencies = np.array(self._latencies)
            errors = np.array(self._errors)
            elapsed = time.time() - self._timestamps[0] if self._timestamps else 1.0

            return {
                "n_requests": n,
                "uptime_s": time.time() - self._start_time,
                "latency_ms_mean": float(latencies.mean()),
                "latency_ms_p50": float(np.percentile(latencies, 50)),
                "latency_ms_p95": float(np.percentile(latencies, 95)),
                "latency_ms_p99": float(np.percentile(latencies, 99)),
                "throughput_qps": float(n / max(elapsed, 0.001)),
                "error_rate": float(errors.mean()),
                "timestamp": time.time(),
            }

    def sse_event(self) -> str:
        """Generate a single SSE event string with current stats."""
        stats = self.stats()
        return f"data: {json.dumps(stats)}\n\n"

    def sse_stream(self, stop_event: Optional[threading.Event] = None):
        """Generator that yields SSE events at the configured interval.

        Args:
            stop_event: if set, the generator stops.

        Yields:
            SSE-formatted strings: "data: {...}\\n\\n"
        """
        while stop_event is None or not stop_event.is_set():
            yield self.sse_event()
            time.sleep(self.update_interval)


def enable_streaming_metrics(server) -> str:
    """Add a /metrics/stream SSE endpoint to a ProductionServer.

    Args:
        server: a qai.ProductionServer instance

    Returns:
        The endpoint path.
    """
    collector = StreamingMetricsCollector()

    # Wrap the server's predict handler to record metrics
    original_handle_predict = server._make_handler.__wrapped__ if hasattr(server._make_handler, '__wrapped__') else None

    # Monkey-patch the batch processor to record metrics
    original_process_batch = server._batch_processor._process_batch

    def instrumented_process_batch(batch):
        import time as _time
        t0 = _time.perf_counter()
        result = original_process_batch(batch)
        elapsed_ms = (_time.perf_counter() - t0) * 1000
        for req in batch:
            success = req._error is None if hasattr(req, '_error') else True
            collector.record(latency_ms=elapsed_ms / max(len(batch), 1), success=success)
        return result

    server._batch_processor._process_batch = instrumented_process_batch
    server._metrics_collector = collector

    # Add SSE endpoint by patching the handler
    # The ProductionServer's _make_handler creates a handler class;
    # we add a GET /metrics/stream route
    original_make_handler = server._make_handler

    def patched_make_handler():
        handler_cls = original_make_handler()

        # Add SSE streaming to do_GET
        original_do_get = handler_cls.do_GET

        def do_GET(self):
            from urllib.parse import urlparse
            path = urlparse(self.path).path
            if path == "/metrics/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                stop = threading.Event()
                for event in server._metrics_collector.sse_stream(stop):
                    try:
                        self.wfile.write(event.encode())
                        self.wfile.flush()
                    except Exception:
                        stop.set()
                        break
            else:
                original_do_get(self)

        handler_cls.do_GET = do_GET
        return handler_cls

    server._make_handler = patched_make_handler
    return "/metrics/stream"


__all__ = ["StreamingMetricsCollector", "enable_streaming_metrics"]
