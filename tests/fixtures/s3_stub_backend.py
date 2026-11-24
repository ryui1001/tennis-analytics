"""A plan-driven stub backend so the S3 export CLI can be tested without a GPU.

``register_backend("s3_stub", StubBackend)`` runs on import. ``detect`` returns
the observations of one entry of the JSON list in ``S3_STUB_PLAN``, one entry
per call in time order — the export walks the thinned grid from the start of
the video, so the entries must be written in that order too. An item without
``contact`` yields an observation with no ground-contact pixel, which is how
the export's no-contact rows are produced.
"""

import json
import os

from tennis_analytics.detect.base import PersonObservation, register_backend


class StubBackend:
    name = "s3_stub"

    def __init__(self) -> None:
        self._plan = json.loads(os.environ.get("S3_STUB_PLAN", "[]"))
        self._calls = 0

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
                    backend="s3_stub",
                )
            )
        return observations

    def stats(self):
        return {"peak_gpu_mb": 0.0}


register_backend("s3_stub", StubBackend)
