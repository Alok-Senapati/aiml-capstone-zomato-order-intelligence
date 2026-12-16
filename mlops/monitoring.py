"""Collect process-local prediction metrics and write redacted JSONL events.

Counters and rolling windows reset when the serving process restarts. The log
persists numeric outputs, artifact versions and timing for offline inspection.
"""

import json
from collections import Counter, deque
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

import numpy as np

LOG = Path("logs/predictions.jsonl")


class Monitoring:
    """Keep process-local prediction counts, a recent flag window and latency samples."""

    def __init__(self):
        """Initialize empty metric windows and the lock for updates and JSONL writes."""
        self.counts = Counter(total_predictions=0, total_errors=0)
        self.flags = deque(maxlen=100)
        self.latencies = deque(maxlen=10_000)
        self.lock = Lock()

    def record(self, endpoint, version, prediction, confidence, latency_ms, flag=None, error=False):
        """Append one prediction event and update counters without storing the request.

        Args:
            endpoint (str): Prediction route that handled the request.
            version (str): Artifact version used by the route.
            prediction (float | None): Numeric model output, if a prediction was returned.
            confidence (float | None): Optional diagnostic score associated with the prediction.
            latency_ms (float): Elapsed request time in milliseconds.
            flag (int | None): Binary cancellation decision, if one was returned.
            error (bool): Whether the HTTP request failed.
        """
        event = dict(
            timestamp=datetime.now(UTC).isoformat(),
            endpoint=endpoint,
            model_version=version,
            prediction=prediction,
            confidence=confidence,
            latency_ms=round(latency_ms, 4),
        )
        with self.lock:
            self.counts["total_predictions"] += 1
            self.counts["total_errors"] += int(error)
            self.latencies.append(latency_ms)
            if flag is not None:
                self.flags.append(flag)
            LOG.parent.mkdir(exist_ok=True)
            with LOG.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event) + "\n")

    def metrics(self):
        """Snapshot the counters, recent cancellation flag share and latency percentiles."""
        with self.lock:
            percentiles = np.percentile(self.latencies, [50, 95, 99]) if self.latencies else [0] * 3
            return dict(
                self.counts,
                flagged_share=sum(self.flags) / max(len(self.flags), 1),
                **dict(zip(["P50_ms", "P95_ms", "P99_ms"], map(float, percentiles), strict=True)),
            )


monitor = Monitoring()
