"""Validate paired_v2 artifacts and stratify complete timings by actual crop counts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median, quantiles

from recover_dm import check_image, require, verify_sampling
from workflow_audit import problems
import spectral_profiles as spectral

NODES = {"2": "sampler", "7": "decode", "24": "face", "44": "eye", "19": "upscale", "40": "save"}


def distribution(numbers):
    q = quantiles(numbers, n=4, method="inclusive") if len(numbers) > 1 else None
    return {"n": len(numbers), "median_s": round(median(numbers), 4), "iqr_s": round(q[2] - q[0], 4) if q else None}


def workload(row):
    return row["face"]["refined"], row["eye"]["refined"]


def exclusion(ref, row):
    if any(x.get("instrumented") for x in (ref, row)):
        return "synchronized diagnostics"
    if any(abs(x["total"] - x["server_s"]) > 1 for x in (ref, row)):
        return "client/server gap over 1 s"
    if workload(ref) != workload(row):
        return "refinement mismatch"
    for stage in ("face", "eye"):
        if any(x[stage]["refined"] == 0 and x[stage]["detector"] != "(no detections)" for x in (ref, row)):
            return "detection without verified refinement"
    return None


def verify_sam(section, eye):
    evidence = re.findall(r"Blackwell SAM encodes=(\d+) hits=(\d+)", section)
    count = eye["refined"]
    if not count and eye["detector"] == "(no detections)":
        require(evidence in ([], [("0", "0")]), "unexpected SAM results")
        return dict(encodes=0, hits=0)
    require(count > 0 and evidence == [("1", str(count - 1))], "missing SAM dispatch or refinement mismatch")
    return dict(encodes=1, hits=count - 1)


def remove_sam(graph):
    eye = graph["44"]["inputs"]
    require(eye["sam_model_opt"] == ["eye-sam", 0], "eye SAM connection")
    node = graph.pop("eye-sam")
    require(node["class_type"] == "BlackwellSamRegions" and set(node["inputs"]) == {"sam_model"}, "SAM class")
    eye["sam_model_opt"] = node["inputs"]["sam_model"]


def verify_kv(section):
    evidence = re.findall(r"Blackwell KV hits=(\d+) misses=(\d+) bypass=(\d+) peak_bytes=(\d+)", section)
    require(len(evidence) == 1, "missing or ambiguous KV evidence")
    hits, misses, bypass, peak = map(int, evidence[0])
    require(hits > 0 and misses > 0 and bypass == 0 and 0 < peak <= 64 << 20, "no bounded KV reuse")
    return dict(hits=hits, misses=misses, peak_bytes=peak)


def remove_kv(graph):
    require(graph["2"]["inputs"]["model"] == ["text-kv", 0], "KV connection")
    cache = graph.pop("text-kv")
    require(cache["class_type"] == "BlackwellTextKV" and set(cache["inputs"]) == {"model"}, "KV class")
    graph["2"]["inputs"]["model"] = cache["inputs"]["model"]


def load(folder, *, allow_interrupted=False):
    require(folder.name != "PROTECTED", "review attempts with protected_pair.py, including retry costs")
    graph = json.loads((folder / "graph.json").read_bytes())
    require(not problems(graph), "conditioning")
    rows = [json.loads(s) for s in (folder / "data.jsonl").read_text().splitlines()]
    log = (folder / "server.log").read_text(errors="replace")
    parts = log.split("got prompt")[1:]
    if allow_interrupted and len(parts) == len(rows) + 1 and "Prompt executed in" not in parts[-1]:
        parts.pop()
    require(len(rows) == len(parts) > 1 and len({r["seed"] for r in rows}) == len(rows), "partial or duplicate")
    require("Anima prepared for dynamic VRAM" in log, "DynamicVRAM")
    for i, (row, section) in enumerate(zip(rows, parts)):
        seed = row["seed"]
        require(row["profile"] == folder.name and row["status"] == "success" and row["warmup"] == (i == 0), "status")
        require(verify_sampling(section, graph) == [row["face"], row["eye"]], "stage evidence")
        if folder.name in spectral.PROFILES:
            row["dispatch"] = spectral.dispatch(section, graph, folder.name)
            if folder.name == "W8QKV":
                row["kernel"] = spectral.verify_w8_trace(section, i == 0)
        if folder.name == "SAM1":
            row["sam"] = verify_sam(section, row["eye"])
        if folder.name == "KV64":
            row["kv"] = verify_kv(section)
        if folder.name == "BLEND":
            require(section.count("Blackwell blend tiles=6 size=3328x4864") == 1, "missing C++ dispatch")
            require(json.loads((folder / "blend.json").read_bytes())["startup_s"] > 0, "missing C++ build evidence")
        if folder.name == "PNG4":
            require(section.count("Blackwell PNG stripes=4 size=3328x4864") == 1, "missing parallel PNG dispatch")
        if folder.name in ("TRT_KF", "TRT_PNG", "TRT_STREAM"):
            require(f"Blackwell RRDB tiles=6 built={int(i == 0)}" in section and "RRDB fallback" not in section,
                    "TensorRT dispatch")
            build = json.loads((folder / "build.json").read_bytes())
            if folder.name == "TRT_STREAM":
                require(build["user_managed"] and "Blackwell RRDB managed=1" in section
                        and "Using default stream in enqueueV3" not in section, "missing managed dispatch")
            require(build["layers"] > 0 and build["build_s"] > 0 and build["context_bytes"] > 0, "engine evidence")
        server = re.findall(r"Prompt executed in ([\d.]+) seconds", section)
        require(len(server) == 1, "completion count")
        row["server_s"] = float(server[0])
        for node in graph.values():
            if "seed" in node["inputs"]:
                node["inputs"]["seed"] = seed
        path = folder / f"s{seed}_n40.png"
        require(check_image(path, (3328, 4864), graph) == row["sha256"], "PNG hash")
        require(all(row["nodes"].get(k, 0) > 0 for k in NODES), "cached node")
    raw = (folder / "monitor.jsonl").read_bytes()
    if allow_interrupted:
        raw = raw.rstrip(b"\x00")
    monitor = [json.loads(s) for s in raw.splitlines()]
    system = json.loads((folder / "system.json").read_bytes())["system"]
    stats = {k: system[k] for k in ("comfyui_version", "pytorch_version")}
    stats.update(max_temp_c=max(r[1] for r in monitor), min_free_ram_mib=min(r[2] for r in monitor),
                 peak_vram_mib=max(r[3] for r in monitor), min_free_disk_mib=min(r[4] for r in monitor),
                 max_monitor_gap_s=round(max(b[0] - a[0] for a, b in zip(monitor, monitor[1:])), 3))
    return graph, rows, stats


def report(path, profiles):
    reference, refs, _ = load(path / "BALANCED")
    report = {}
    for profile in profiles:
        graph, rows, telemetry = load(path / profile)
        require([r["seed"] for r in rows] == [r["seed"] for r in refs], "inconsistent seed order")
        if profile in ("TRT_KF", "TRT_PNG", "TRT_STREAM"):
            require(graph["19"]["class_type"] == "BlackwellTrtUpscale", "TensorRT upscaler")
            graph["19"]["class_type"] = "ImageUpscaleWithModel"
        if profile == "KV64":
            remove_kv(graph)
        if profile == "SAM1":
            remove_sam(graph)
        if profile in ("PNG1", "PNG4", "BLEND", "KV64", "TRT_PNG", "SAM1"):
            require(graph["40"]["inputs"].pop("format.compression_level") == 1, "PNG")
        if profile in ("HYPERSPEED", "TRT_KF", "TRT_STREAM"):
            for nid, target, threshold in (("102", "2", 0.20), ("103", "24", 0.25)):
                patch = graph.pop(nid)
                require(patch["class_type"] == "AnimaTeaCache" and patch["inputs"]["threshold"] == threshold, "cache")
                require(graph[target]["inputs"]["model"] == [nid, 0], "cache connection")
                graph[target]["inputs"]["model"] = patch["inputs"]["model"]
            require(graph["40"]["inputs"].pop("format.compression_level") == 1, "PNG")
        if profile.startswith("GUARD_"):
            targets = {"GUARD_K": ["2"], "GUARD_FACE": ["24"], "GUARD_EYE": ["44"], "GUARD_KF": ["2", "24"]}
            for target in targets[profile]:
                key = f"guard-{target}"
                require(graph[target]["inputs"]["model"] == [key, 0], "guarded connection")
                cache = graph.pop(key)
                require(cache["class_type"] == "BlackwellGuardedCache", "guarded class")
                graph[target]["inputs"]["model"] = cache["inputs"]["model"]
        require(graph == reference, "unexpected workflow difference")
        groups = defaultdict(list)
        for ref, row in zip(refs[1:], rows[1:]):
            reason = exclusion(ref, row)
            if reason:
                row["excluded"] = reason
                continue
            faces, eyes = workload(row)
            groups[f"faces={faces},eyes={eyes}"].append((ref, row))
        strata = {}
        for key, pairs in groups.items():
            strata[key] = {
                "seeds": [r["seed"] for _, r in pairs],
                "client": distribution([r["total"] for _, r in pairs]),
                "paired_difference_vs_balanced": distribution([r["total"] - b["total"] for b, r in pairs]),
                "stage_s": {name: distribution([r["nodes"][k] for _, r in pairs])["median_s"] for k, name in NODES.items()},
            }
        report[profile] = dict(telemetry=telemetry, groups=strata, rows=rows)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--profiles", nargs="+", default=["BALANCED", "HYPERSPEED", "QUALITY", "PORTABLE"])
    args = p.parse_args()
    print(json.dumps(report(args.folder, args.profiles), indent=2))
