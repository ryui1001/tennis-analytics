"""A plan-driven stub backend so the acceptance CLI can be tested without a GPU.

``register_backend("stub", StubBackend)`` runs on import. ``detect`` returns
the observations of one entry of the JSON list in ``S2_STUB_PLAN``, one entry
per call in order — the CLI walks the annotated frames in time order, so the
entries must be written in that order too.
"""

import json
import os

from tennis_analytics.detect.base import PersonObservation, register_backend


class StubBackend:
    name = "stub"

    def __init__(self) -> None:
        self._plan = json.loads(os.environ.get("S2_STUB_PLAN", "[]"))
        self._calls = 0

    def detect(self, frame_bgr):
        entry = self._plan[self._calls] if self._calls < len(self._plan) else []
        self._calls += 1
        observations = []
        for item in entry:
            bbox = tuple(float(value) for value in item["bbox"])
            contact = item.get("contact")
            centre = contact if contact else ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)
            ankle = float(item.get("ankle_conf", 0.9))
            observations.append(
                PersonObservation(
                    bbox_px=bbox,
                    key_px={
                        "left_ankle": (centre[0], centre[1] - 20.0),
                        "right_ankle": (centre[0] + 4.0, centre[1] - 20.0),
                    },
                    key_conf={"left_ankle": ankle, "right_ankle": ankle},
                    contact_px=tuple(contact) if contact else None,
                    contact_m=None,
                    contact_conf=float(item.get("contact_conf", 0.8)),
                    confidence=float(item.get("confidence", 0.8)),
                    backend="stub",
                )
            )
        return observations

    def stats(self):
        return {"peak_gpu_mb": 0.0}


register_backend("stub", StubBackend)
