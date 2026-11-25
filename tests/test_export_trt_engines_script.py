"""Tests for the TensorRT engine export CLI.

This environment has no TensorRT, so the graceful exit-1 path is the one that
runs end to end; the plan and the reason strings are pinned so the message a
user sees without TensorRT is the tested one.
"""

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "export_trt_engines.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("export_trt_engines", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_plan_pins_the_engine_shapes() -> None:
    module = _load_module()
    plan = module.build_plan("weights/yolo11s.pt", "weights/yolo11s-pose.pt")
    assert plan[0]["weights"] == "weights/yolo11s.pt"
    assert plan[0]["format"] == "engine"
    assert plan[0]["imgsz"] == [1088, 1920]
    assert plan[0]["half"] is True
    assert plan[1]["weights"] == "weights/yolo11s-pose.pt"
    assert plan[1]["format"] == "engine"
    assert plan[1]["imgsz"] == 320
    assert plan[1]["half"] is True


def test_main_exits_one_with_a_clear_message_when_tensorrt_is_absent(
    capsys, monkeypatch
) -> None:
    module = _load_module()
    monkeypatch.setattr(
        module, "unavailable_reason", lambda: "tensorrt is not installed"
    )
    assert module.main([]) == 1
    out = capsys.readouterr().out
    assert "cannot export" in out
    assert "tensorrt" in out.lower()


def test_unavailable_reason_names_the_missing_prerequisite_here() -> None:
    module = _load_module()
    try:
        import tensorrt  # noqa: F401

        installed = True
    except ImportError:
        installed = False

    reason = module.unavailable_reason()

    if not installed:
        assert reason is not None
        assert "tensorrt" in reason.lower()
    else:
        assert reason is None or "cuda" in reason.lower()
