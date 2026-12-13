from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "blackwell"))
from gpu_guard import external_usage, Guard  # noqa: E402


def test_detect_external_memory_without_counting_worker_or_duplicate_counters():
    samples = [("pid_12_luid_gpu0", 6 << 30), ("pid_99_luid_gpu0", 1024 << 20),
               ("pid_99_luid_gpu1", 912 << 20), ("pid_2_luid_gpu0", 100 << 20), ("_total", 7 << 30)]
    assert external_usage(samples, {12}) == {99: 1024}
    assert external_usage(samples, {12, 99}) == {}


def test_new_gpu_load_after_startup(monkeypatch):
    with Guard() as g:
        monkeypatch.setattr(g, "read", lambda: [])
        g.check()
        monkeypatch.setattr(g, "read", lambda: [("pid_4294967294_gpu", 2 << 30)])
        with pytest.raises(RuntimeError, match="External GPU memory"):
            g.check()

def test_only_stable_overlay_same_instance(monkeypatch):
    from types import SimpleNamespace
    import gpu_guard

    monkeypatch.setenv("ProgramFiles", "C:/Apps")
    monkeypatch.setenv("BLACKWELL_OVERLAY_START", "10.5")
    overlay = SimpleNamespace(exe=lambda: gpu_guard.os.path.join("C:/Apps", "NVIDIA Corporation", "NVIDIA App",
                                                                 "CEF", "NVIDIA Overlay.exe"), create_time=lambda: 10.5)
    monkeypatch.setattr(gpu_guard.psutil, "Process", lambda pid: overlay)
    assert gpu_guard.desktop_overlay(11, 1116, 1116)
    assert not gpu_guard.desktop_overlay(11, 1116, None)
    assert not gpu_guard.desktop_overlay(11, 1181, 1116)
    assert not gpu_guard.desktop_overlay(11, 2048, 2048)
    overlay.create_time = lambda: 11
    assert not gpu_guard.desktop_overlay(11, 1116, 1116)
    overlay.create_time = lambda: 10.5
    overlay.exe = lambda: "game.exe"
    assert not gpu_guard.desktop_overlay(11, 1116, 1116)
