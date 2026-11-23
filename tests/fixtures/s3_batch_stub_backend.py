"""A plan-driven stub backend that only implements ``detect_batch``.

The S3 export must switch to ``detect_batch`` when a backend offers one; this
stub has no ``detect`` at all, so a script that still calls it fails loudly.
The plan is consumed one entry per frame in call order, exactly like
``fixtures.s3_stub_backend``, so the two backends must produce byte-identical
caches.
"""

import json
import os

from tennis_analytics.detect.base import PersonObservation, register_backend


class BatchStubBackend:
    name = "s3_batch_stub"

    def __init__(self) -> None:
        self._plan = json.loads(os.environ.get("S3_STUB_PLAN", "[]"))
        self._calls = 0

    def detect_batch(self, frames_bgr, cals=None, *, batch_size=4):
        rows = []
        for _ in frames_bgr:
            entry = self._plan[self._calls] if self._calls < len(self._plan) else []
            self._calls += 1
            observations = []
            for item in entry:
                bbox = tuple(float(value) for value in item["bbox"])
                contact = item.get("contact")
                observations.append(
                    PersonObservation(
                        bbox_px=bbox,
                        key_px={},
                        key_conf={},
                        contact_px=tuple(contact) if contact else None,
                        contact_m=None,
                        contact_conf=float(item.get("contact_conf", 0.8)),
                        confidence=float(item.get("confidence", 0.8)),
                        backend="s3_batch_stub",
                    )
                )
            rows.append(observations)
        return rows

    def stats(self):
        return {"peak_gpu_mb": 0.0}


register_backend("s3_batch_stub", BatchStubBackend)
