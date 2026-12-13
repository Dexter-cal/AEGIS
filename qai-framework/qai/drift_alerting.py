"""
qai.drift_alerting — production drift detection with alerting.

Extends qai.DriftDetector with:
  - AlertCallback system (webhook, email, Slack, custom)
  - Threshold-based alerting (drift > threshold → fire callback)
  - Debouncing (don't alert more than once per cooldown period)
  - Alert history log

Usage:
    import qai
    detector = qai.DriftAlertDetector(
        baseline=X_train,
        threshold=0.1,
        on_alert=lambda alert: print(f"DRIFT: {alert}"),
    )
    detector.check(X_new_batch)
"""
from __future__ import annotations
import time, json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
import numpy as np

from qai.drift import DriftDetector, DriftReport


@dataclass
class DriftAlert:
    """A drift alert."""
    timestamp: float
    method: str
    overall_score: float
    threshold: float
    drifted_features: List[int]
    n_features_drifted: int
    baseline_size: int
    new_size: int
    message: str = ""

    def __str__(self):
        return (f"[DriftAlert] {self.method}: {self.n_features_drifted} features "
                f"drifted (score={self.overall_score:.4f}, threshold={self.threshold})")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp, "method": self.method,
            "overall_score": self.overall_score, "threshold": self.threshold,
            "drifted_features": self.drifted_features,
            "n_features_drifted": self.n_features_drifted,
            "baseline_size": self.baseline_size, "new_size": self.new_size,
            "message": self.message,
        }


class DriftAlertDetector:
    """Drift detector with alerting capabilities.

    Args:
        baseline: training-distribution data
        method: "ks", "psi", "kl", or "ensemble"
        threshold: overall score above which to fire an alert
        on_alert: callback function called with a DriftAlert when drift exceeds threshold
        cooldown_s: minimum seconds between alerts (debounce, default 300 = 5 min)
        min_batch_size: minimum new samples before checking (default 10)
    """

    def __init__(self, baseline, method: str = "ensemble",
                 threshold: float = 0.1,
                 on_alert: Optional[Callable[[DriftAlert], None]] = None,
                 cooldown_s: float = 300.0,
                 min_batch_size: int = 10):
        self.detector = DriftDetector(baseline=baseline, method=method)
        self.threshold = threshold
        self.on_alert = on_alert
        self.cooldown_s = cooldown_s
        self.min_batch_size = min_batch_size
        self._last_alert_time = 0.0
        self.alert_history: List[DriftAlert] = []
        self._callbacks: List[Callable[[DriftAlert], None]] = []
        if on_alert:
            self._callbacks.append(on_alert)

    def add_callback(self, fn: Callable[[DriftAlert], None]):
        """Add an alert callback."""
        self._callbacks.append(fn)

    def check(self, new_batch) -> Optional[DriftAlert]:
        """Check a new batch for drift. Returns DriftAlert if drift detected, else None.

        Args:
            new_batch: new data (n_samples, n_features)

        Returns:
            DriftAlert if drift exceeded threshold and cooldown passed, else None.
        """
        new = np.asarray(new_batch, dtype=float)
        if new.ndim == 1:
            new = new.reshape(-1, 1)
        if len(new) < self.min_batch_size:
            return None

        report = self.detector.detect(new)

        # Check threshold
        should_alert = (
            report.drifted and
            report.overall_score > self.threshold and
            time.time() - self._last_alert_time > self.cooldown_s
        )

        if not should_alert:
            return None

        alert = DriftAlert(
            timestamp=time.time(),
            method=report.method,
            overall_score=report.overall_score,
            threshold=self.threshold,
            drifted_features=report.drifted_features,
            n_features_drifted=len(report.drifted_features),
            baseline_size=report.baseline_size,
            new_size=report.new_size,
            message=f"Drift detected on {len(report.drifted_features)} features "
                    f"(score={report.overall_score:.4f} > threshold={self.threshold})",
        )

        self.alert_history.append(alert)
        self._last_alert_time = alert.timestamp

        # Fire callbacks
        for cb in self._callbacks:
            try:
                cb(alert)
            except Exception:
                pass  # don't let a broken callback break the detector

        return alert

    def stats(self) -> Dict[str, Any]:
        """Return alert statistics."""
        return {
            "n_alerts": len(self.alert_history),
            "last_alert": self.alert_history[-1].to_dict() if self.alert_history else None,
            "cooldown_s": self.cooldown_s,
            "threshold": self.threshold,
            "time_since_last_alert_s": time.time() - self._last_alert_time if self._last_alert_time else None,
        }


def webhook_callback(url: str, timeout: float = 5.0) -> Callable[[DriftAlert], None]:
    """Create a webhook callback that POSTs the alert as JSON.

    Args:
        url: webhook URL (e.g. Slack incoming webhook, custom endpoint)
        timeout: request timeout in seconds

    Returns:
        A callback function suitable for DriftAlertDetector.add_callback().
    """
    import urllib.request

    def callback(alert: DriftAlert):
        try:
            data = json.dumps(alert.to_dict()).encode("utf-8")
            req = urllib.request.Request(
                url, data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=timeout)
        except Exception:
            pass  # don't crash the detector on webhook failure

    return callback


__all__ = ["DriftAlertDetector", "DriftAlert", "webhook_callback"]
