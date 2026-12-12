import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "blackwell" / "handoff"))
import owner  # noqa: E402


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    for name, path in (("RUNS", tmp_path), ("GPU", tmp_path / "gpu.lock"), ("OWNER", tmp_path / "owner.json"),
                       ("HANDOFF", tmp_path / "handoff.md")):
        monkeypatch.setattr(owner, name, str(path))
    monkeypatch.setattr(owner, "caller", lambda: psutil.Process())
    return tmp_path


def test_redirector_records_live_runner(scratch):
    code = (
        f"import sys; sys.path.insert(0, {str(Path(owner.__file__).parent)!r}); import owner; "
        f"owner.GPU={owner.GPU!r}; sys.exit(owner.main(sys.argv))"
    )
    subprocess.run([sys.executable, "-c", code, "gpu-acquire", "probe"], check=True)
    assert owner.gpu_busy()["pid"] == os.getpid()
    assert owner.gpu_acquire("second") == 1
    subprocess.run([sys.executable, "-c", code, "gpu-release"], check=True)
    assert not Path(owner.GPU).exists()


def test_handoff_claim_requires_exit_and_fresh_artifacts(scratch, monkeypatch, capsys):
    monkeypatch.setattr(psutil, "process_iter", lambda *a: [])
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess([], 0, stdout=""))
    assert owner.main(["owner", "claim"]) == 1
    capsys.readouterr()
    assert owner.main(["owner", "transfer", str(os.getpid())]) == 0
    assert owner.main(["owner", "transfer", str(os.getpid())]) == 1
    assert owner.main(["owner", "hook-stop"]) == 0
    assert json.loads(capsys.readouterr().out)["continue"] is False
    final = scratch / "codex_handoff" / "last-message.txt"
    final.parent.mkdir()
    final.write_text("ready")
    Path(owner.HANDOFF).write_text("ready")
    time.sleep(0.02)
    assert owner.main(["owner", "finished", "0"]) == 0
    assert owner.main(["owner", "claim"]) == 1
    monkeypatch.setattr(owner, "alive", lambda *a: False)
    assert owner.validate() == []
    os.utime(final, (1, 1))
    assert owner.main(["owner", "claim"]) == 1
    final.write_text("updated")
    assert owner.main(["owner", "claim"]) == 0


def test_failure_never_claimed(scratch):
    assert owner.main(["owner", "transfer", str(os.getpid())]) == 0
    assert owner.main(["owner", "finished", "1"]) == 0
    assert "missing successful handoff completion" in owner.validate()
