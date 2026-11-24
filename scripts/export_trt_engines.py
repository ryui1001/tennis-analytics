#!/usr/bin/env python3
"""Export the TensorRT engines the S3 exporter can run inference on.

``yolo11s.pt`` becomes a fixed-shape ``1088x1920`` fp16 engine — the letterbox
size a 16:9 1080p (or 4K) frame reaches at ``imgsz=1920``, which is what
``_aligned_imgsz`` asks the detector for — and ``yolo11s-pose.pt`` becomes a
``320`` fp16 engine for the cropped-pose stage. Building an engine needs the
TensorRT toolkit on a CUDA GPU; without either the script says exactly what
is missing and exits 1 rather than silently writing a CPU engine nobody asked
for. The exported ``.engine`` files land next to their ``.pt`` sources and are
selected by pointing ``YoloPoseBackend`` at them (``.engine`` paths skip the
``.to('cuda')`` move because they are already compiled for the GPU).
"""

import argparse

DET_WEIGHTS = "weights/yolo11s.pt"
POSE_WEIGHTS = "weights/yolo11s-pose.pt"
DET_IMGSZ = [1088, 1920]
POSE_IMGSZ = 320


def build_plan(det_weights: str, pose_weights: str) -> list[dict]:
    """The two Ultralytics export calls, detection first, both fp16."""
    return [
        {
            "weights": det_weights,
            "format": "engine",
            "imgsz": list(DET_IMGSZ),
            "half": True,
        },
        {
            "weights": pose_weights,
            "format": "engine",
            "imgsz": POSE_IMGSZ,
            "half": True,
        },
    ]


def unavailable_reason() -> str | None:
    """Why a TensorRT build cannot run here, or ``None`` when it can."""
    try:
        import tensorrt  # noqa: F401
    except ImportError:
        return (
            "tensorrt is not installed: install the TensorRT runtime and its "
            "Python bindings to build GPU engines"
        )
    import torch

    if not torch.cuda.is_available():
        return "CUDA is not available: TensorRT engines must be built on a CUDA GPU"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--det-weights", default=DET_WEIGHTS)
    parser.add_argument("--pose-weights", default=POSE_WEIGHTS)
    parser.add_argument(
        "--device", default="0", help="CUDA device index for the build (default: 0)"
    )
    args = parser.parse_args(argv)

    reason = unavailable_reason()
    if reason is not None:
        print(f"cannot export TensorRT engines: {reason}")
        return 1

    from ultralytics import YOLO

    for step in build_plan(args.det_weights, args.pose_weights):
        print(
            f"exporting {step['weights']} -> engine "
            f"imgsz={step['imgsz']} fp16 on cuda:{args.device}"
        )
        YOLO(step["weights"]).export(
            format=step["format"],
            imgsz=step["imgsz"],
            half=step["half"],
            device=int(args.device),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
