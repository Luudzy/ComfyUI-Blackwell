import json
from pathlib import Path
import sys

import pytest

B = Path(__file__).resolve().parents[2] / "benchmarks" / "blackwell"
sys.path.insert(0, str(B))
from paired_v2 import workflow  # noqa: E402
from sampling_v3 import DAILY, OPTIONS, REFERENCE, STAGES, analyze, configure, plan  # noqa: E402
from workflow_audit import problems  # noqa: E402


@pytest.mark.parametrize("size", [2, 3, 4, 5, 8, 11])
def test_counterbalance_nonadjacent(size):
    measured = list(range(1, size+1))
    warm, *jobs = plan([0, *measured], "daily")
    assert warm == ("warmup", 0)
    assert all(a[1] != b[1] for a, b in zip(jobs, jobs[1:]))
    for arm in ("control", "candidate"):
        assert sorted(s for label, s in jobs if label == arm) == measured
    first = [next(k for k, s in jobs if s == seed) for seed in measured]
    assert abs(first.count("control")-first.count("candidate")) <= 1


def test_invalid_screen():
    for seeds, option in (([1, 1, 2], "daily"), ([1, 3], "daily"), ([1, 2, 3], "all")):
        with pytest.raises(ValueError):
            plan(seeds, option)


def test_isolated_changes_and_semantics():
    base = workflow(B / "v5-reference.json", "PNG1")
    for option in OPTIONS:
        ref = configure(base, option, "control")
        other = configure(base, option, "candidate")
        assert not problems(ref) and not problems(other)
        assert ref == configure(base, option, "warmup")
        assert tuple(ref[n]["inputs"]["steps"] for n in STAGES) == (REFERENCE if option == "daily" else DAILY)
        assert ref.keys() == other.keys()
        changed = [(nid, k) for nid in ref for k, value in ref[nid]["inputs"].items()
                   if value != other[nid]["inputs"][k]]
        assert len(changed) == (3 if option == "daily" else 2 if option.startswith("turbo") else 1)
        assert all(n in STAGES and k in {"steps", "sampler_name", "cfg", "scheduler", "denoise"} for n, k in changed)
    assert base == workflow(B / "v5-reference.json", "PNG1")


def test_replay_validates_order_counts_and_excludes_missing_eye(tmp_path, monkeypatch):
    spec = {"seeds": [301, 302, 303], "option": "daily"}
    graph = workflow(B / "v5-reference.json", "BALANCED")
    (tmp_path / "study.json").write_text(json.dumps(spec))
    (tmp_path / "graph.json").write_text(json.dumps(graph))
    rows = []
    log = "Anima prepared for dynamic VRAM\n"
    empty = {"detector": "(no detections)", "refined": 0, "crops": []}
    for index, (arm, seed) in enumerate(plan(spec["seeds"], spec["option"])):
        k, _, eye = DAILY if arm == "candidate" else REFERENCE
        log += f"got prompt\n{k}/{k}\n0: 640x448 (no detections), 20ms\n"
        if seed == 302 and arm == "control":
            eyes = {"detector": "1 eye", "refined": 1, "crops": [[512, 224]]}
            log += f"0: 640x448 1 eye, 20ms\nsegment upscale for x -> (512, 224)\n{eye}/{eye}\n[Impact Pack] vae decoded\n"
        else:
            eyes = empty
            log += "0: 640x448 (no detections), 20ms\n"
        log += "Prompt executed in 30.0 seconds\n"
        rows.append(dict(profile=tmp_path.name, arm=arm, seed=seed, warmup=not index, total=30.0,
                         status="success", sha256="synthetic", face=empty, eye=eyes,
                         nodes={n: 1 for n in (*STAGES, "7", "19", "40")}))
    (tmp_path / "server.log").write_text(log)
    path = tmp_path / "data.jsonl"
    monkeypatch.setattr("recover_dm.check_image", lambda *a: "synthetic")
    path.write_text("\n".join(map(json.dumps, rows)))
    data = analyze(tmp_path)
    assert data["excluded"] == {302: "refinement mismatch"}
    assert list(data["groups"]) == ["faces=0,eyes=0"]
    rows[-1]["arm"] = "candidate"
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="order"):
        analyze(tmp_path)
