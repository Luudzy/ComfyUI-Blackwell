import asyncio
from contextlib import nullcontext
from io import BytesIO
import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image, PngImagePlugin
import pytest

B = Path(__file__).resolve().parents[2] / "benchmarks/blackwell"
sys.path.insert(0, str(B))
from experimental_nodes.blackwell_detector import Observed  # noqa: E402
import paired_v2 as runner  # noqa: E402
import protected_pair as policy  # noqa: E402
from paired_report import load  # noqa: E402


def detections(face=(0.8,), eye=(0.8, 0.9)):
    return {k: dict(stage=k, threshold=0.4, items=[dict(score=v, bbox=[0, 0, 1, 1]) for v in values])
            for k, values in (("face", face), ("eye", eye))}


def test_subpack_array_scores_pass_through(caplog):
    result = (None, [SimpleNamespace(confidence=np.array([0.45]), bbox=[1, 2, 3, 4])])
    recorded = []
    detector = SimpleNamespace(detect=lambda *a, **kw: recorded.append((a, kw)) or result, setAux=recorded.append)
    wrapped = Observed(detector, "face")
    wrapped.setAux("face")
    with caplog.at_level(logging.INFO):
        assert wrapped.detect(None, 0.4, 8, 2.5, 10, detailer_hook=None) is result
    assert recorded == ["face", ((None, 0.4, 8, 2.5, 10), {"detailer_hook": None})]
    assert '"score": 0.45' in caplog.text


def test_no_threshold_rewrite_and_no_assumption_about_visibility():
    original = runner.workflow(B / "v5-reference.json", "PNG1", steps=runner.DAILY)
    policy.monitor_graph(original)
    fast = runner.workflow(B / "v5-reference.json", "PROTECTED", steps=runner.DAILY)
    assert policy.restore(fast) == original
    assert fast["2"]["inputs"]["model"] == ["102", 0]
    counts = dict(face={"refined": 1}, eye={"refined": 2})
    assert policy.risks(detections(), counts) == []
    assert policy.risks(detections((0.455,)), counts) == ["face margin"]
    counts["eye"]["refined"] = 1
    assert policy.risks(detections(), counts) == ["eye incomplete"]
    assert policy.risks(detections(eye=(0.9,)), counts) == ["eye count"]
    entries = detections()
    entries["eye"]["threshold"] = 0.3
    with pytest.raises(ValueError):
        policy.risks(entries, counts)


def test_guarded_benchmark_retries_once_and_bills_both_attempts(monkeypatch, tmp_path):
    folder = tmp_path / "PROTECTED"
    folder.mkdir()
    base = runner.workflow(B / "v5-reference.json", "PROTECTED", steps=runner.DAILY)
    (folder / "graph.json").write_text(json.dumps(base))
    calls = []

    def start(*args, **kwargs):
        return SimpleNamespace(poll=lambda: 0 if len(calls) == 3 else None)

    async def fake_server(url, graph, seed, target, trace):
        calls.append((target.name, seed))
        trace["start_unix_s"] = 0
        obs = detections(eye=(0.82,)) if seed == 33 else detections()
        lines = ["got prompt", "Anima prepared for dynamic VRAM", "20/20"]
        for stage, steps in (("face", 16), ("eye", 10)):
            count = len(obs[stage]["items"])
            lines += [f"0: 640x448 {count} {stage}, 8.2ms", "Blackwell regions " + json.dumps(obs[stage])]
            lines.extend([f"segment upscale for crop -> (512, 300) {steps}/{steps} [Impact Pack] vae decoded"] * count)
        lines.append("Prompt executed in 0.01 seconds")
        with (folder / "server.log").open("a") as log:
            print("\n".join(lines), file=log)
        png = PngImagePlugin.PngInfo()
        png.add_text("prompt", json.dumps(graph))
        blob = BytesIO()
        Image.new("RGB", (3328, 4864)).save(blob, "PNG", pnginfo=png, compress_level=1)
        (folder / "output" / f"{len(calls)}.png").write_bytes(blob.getvalue())
        (target / f"s{seed}_n40.png").write_bytes(blob.getvalue())
        return 0.01, {k: 0.001 for k in ("2", "7", "24", "44", "19", "40")}

    sock = SimpleNamespace(bind=lambda _: None)
    monkeypatch.setattr(runner, "socket", SimpleNamespace(socket=lambda: nullcontext(sock)))
    monkeypatch.setattr(runner.psutil, "Popen", start)
    monkeypatch.setattr(runner, "urlopen", lambda *a, **k: BytesIO(b"{}"))
    monkeypatch.setattr(runner, "run", fake_server)
    asyncio.run(runner.batch(folder, "PROTECTED", base, [32, 33], tmp_path))
    assert calls == [("candidate", 32), ("candidate", 33), ("fallback", 33)]
    result = policy.analyze(folder)
    assert result[33]["prompt_sum_s"] == 0.02
    assert result[33]["review"] == ["eye count"]
    assert result[33]["selected"] == "fallback" and result[32]["warmup"]
    with pytest.raises(ValueError):
        load(folder)
    text = (folder / "data.jsonl").read_text()
    (folder / "data.jsonl").write_text("\n".join(text.splitlines()[:2]))
    with pytest.raises(ValueError):
        policy.analyze(folder)
