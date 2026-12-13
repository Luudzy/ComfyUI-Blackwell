"""Explicit front-facing portrait fixture. Keep attempts separate from unprotected timings."""
from copy import deepcopy
import json
import math
from pathlib import Path
import re
import sys

from recover_dm import check_image, require, verify_sampling
from workflow_audit import problems

# The corrected V2 seed 441 face confidence moved by 0.054. Include rounding uncertainty.
# This is a replay hypothesis, not a calibrated operating point.
MARGIN = 0.055
TARGETS = (("face", "24", 1), ("eye", "44", 2))


def monitor_graph(graph):
    for stage, key, _ in TARGETS:
        inputs = graph[key]["inputs"]
        nid = f"region-{stage}"
        require(nid not in graph and inputs["bbox_threshold"] == 0.4, "unexpected detector configuration")
        origin, slot = inputs["bbox_detector"]
        name = "bbox/face_yolov8m.pt" if stage == "face" else "bbox/eye_yolov8s.pt"
        require(slot == 0 and graph[origin]["class_type"] == "UltralyticsDetectorProvider"
                and graph[origin]["inputs"]["model_name"] == name, "unexpected detector")
        graph[nid] = {"class_type": "BlackwellRegions", "inputs": {"stage": stage, "detector": inputs["bbox_detector"]}}
        inputs["bbox_detector"] = [nid, 0]


def restore(graph):
    full = deepcopy(graph)
    for nid, target, threshold in (("102", "2", 0.20), ("103", "24", 0.25)):
        node = full.pop(nid)
        require(node["class_type"] == "AnimaTeaCache" and node["inputs"]["threshold"] == threshold
                and full[target]["inputs"]["model"] == [nid, 0], "unexpected cache configuration")
        full[target]["inputs"]["model"] = node["inputs"]["model"]
    require(not problems(full), "invalid fallback conditioning")
    return full


def evidence(section):
    entries = [json.loads(match) for match in re.findall(r"Blackwell regions (\{[^\r\n]+\})", section)]
    require([e["stage"] for e in entries] == ["face", "eye"], "missing or duplicate detector evidence")
    return {e["stage"]: e for e in entries}


def risks(entries, stages):
    reasons = []
    for stage, _, expected in TARGETS:
        item = entries[stage]
        require(item["threshold"] == 0.4, "threshold changed")
        scores = [v["score"] for v in item["items"]]
        require(all(math.isfinite(v) and 0 <= v <= 1 for v in scores), "invalid detector confidence")
        if len(scores) != expected:
            reasons.append(stage + " count")
        if stages[stage]["refined"] != len(scores):
            reasons.append(stage + " incomplete")
        if any(s - item["threshold"] <= MARGIN + 1e-9 for s in scores):
            reasons.append(stage + " margin")
    return reasons


def analyze(folder):
    base = json.loads((folder / "graph.json").read_bytes())
    require(not problems(base), "conditioning")
    require([base[n]["inputs"]["steps"] for n in ("2", "24", "44")] == [20, 16, 10], "schedule")
    require(base["40"]["inputs"].get("format.compression_level") == 1, "compression")
    expected = json.loads((folder / "seeds.json").read_bytes())
    rows = [json.loads(row) for row in (folder / "data.jsonl").read_text().splitlines()]
    sections = (folder / "server.log").read_text(errors="replace").split("got prompt")[1:]
    require(len(rows) == len(sections) and len(rows) > 1, "partial series")
    require(len(list((folder / "output").rglob("*.png"))) == len(rows), "file count")
    pending, done = None, {}
    for row, section in zip(rows, sections):
        seed, arm = row["seed"], row["arm"]
        require(row["profile"] == "PROTECTED" and row["status"] == "success" and not row["instrumented"], "status")
        require(row["warmup"] == (not done), "warmup")
        require(seed not in done and (arm == "candidate" if pending is None else
                                    arm == "fallback" and seed == pending["seed"]), "bad retry order")
        require(section.count("Prompt executed in") == 1, "missing or duplicate completion")
        graph = restore(base) if pending else deepcopy(base)
        for node in graph.values():
            if "seed" in node["inputs"]:
                node["inputs"]["seed"] = seed
        require(verify_sampling(section, graph) == [row["face"], row["eye"]], "refinement")
        require(all(row["nodes"].get(k, 0) > 0 for k in ("2", "7", "24", "44", "19", "40")), "cached node")
        require(check_image(folder / arm / f"s{seed}_n40.png", (3328, 4864), graph) == row["sha256"], "image changed")
        entries = evidence(section)
        reasons = risks(entries, row)
        require(entries == row["regions"] and reasons == row["risk"], "detector evidence")
        if pending is None and reasons:
            pending = row
            continue
        attempts = [pending, row] if pending else [row]
        client_total = sum(r["total"] for r in attempts)
        require(row["elapsed_checked_s"] >= client_total, "incomplete elapsed time")
        done[seed] = dict(warmup=row["warmup"], selected=arm, reason=attempts[0]["risk"],
                          review=reasons, refined=[row["face"]["refined"], row["eye"]["refined"]],
                          prompt_sum_s=client_total, elapsed_checked_s=row["elapsed_checked_s"])
        pending = None
    require(pending is None and len(done) > 1 and list(done) == expected, "incomplete or reordered study")
    return done


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2))
