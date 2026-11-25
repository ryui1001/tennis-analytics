"""A stub whose ``detect_batch`` cannot accept calibrations.

The S3 export calls ``detect_batch(frames, cals)``; a mock that only declares
``detect_batch(frames)`` raises ``TypeError`` at the call site, and the export
must fall back to per-frame ``detect`` instead of dying. ``detect`` answers
from ``S3_STUB_PLAN`` exactly like ``fixtures.s3_stub_backend``, so the two
must produce byte-identical caches.
"""

import json
import os

from tennis_analytics.detect.base import PersonObservation, register_backend


class TypeErrorStubBackend:
    name = "s3_typeerror_stub"

    def __init__(self) -> None:
        self._plan = json.loads(os.environ.get("S3_STUB_PLAN", "[]"))
        self._calls = 0

    def detect_batch(self, frames_bgr):
        raise AssertionError("a detect_batch without cals must never run")

    def detect(self, frame_bgr):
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
                    backend="s3_typeerror_stub",
                )
            )
        return observations

    def stats(self):
        return {"peak_gpu_mb": 0.0}


register_backend("s3_typeerror_stub", TypeErrorStubBackend)
