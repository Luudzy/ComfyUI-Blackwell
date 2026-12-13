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
