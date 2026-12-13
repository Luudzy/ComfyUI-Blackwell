"""Two-arm screens in one resident server. Never infer quality from timing."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from statistics import median

from recover_dm import require

REFERENCE = (30, 24, 16)
DAILY = (20, 16, 10)
GRID = ((30, 24, 20, 18, 16, 14, 12, 10, 8), (24, 20, 16, 14, 12, 10, 8), (16, 12, 10, 8, 6))
AXES = ("k", "face", "eye")
STAGES = ("2", "24", "44")
SAMPLERS = ("euler_ancestral", "euler", "heun", "res_multistep")
OPTIONS = ["daily"] + [f"{key}={n}" for key, values, default in zip(AXES, GRID, DAILY)
                        for n in values if n != default]
OPTIONS += [f"sampler={s}" for s in SAMPLERS[1:]]
OPTIONS += ["cfg=3.5", "cfg=2", "cfg=1", "turbo=12", "turbo=10", "turbo=8",
            "face-denoise=0.35", "eye-denoise=0.4", "scheduler=simple", "scheduler=beta"]


def plan(seeds, option):
    require(option in OPTIONS, "unknown study")
    require(len(seeds) >= 3 and len(seeds) == len(set(seeds)), "need warmup and at least two unique measured seeds")
    # Cross the order of both arms for consecutive seeds. Never submit the same
    # seed twice in a row, even for an edit confined to a downstream Detailer.
    jobs = [("warmup", seeds[0])]
    for i in range(1, len(seeds), 2):
        a, b = seeds[i], seeds[i+1] if i+1 < len(seeds) else None
        if b is not None:
            jobs.extend([("control", a), ("candidate", b), ("candidate", a), ("control", b)])
        else:
            jobs.insert(-1, ("control", a))
            jobs.append(("candidate", a))
    require(all(x[1] != y[1] for x, y in zip(jobs, jobs[1:])), "adjacent seed reuse")
    return jobs


def configure(base, option, arm):
    require(option in OPTIONS and arm in ("candidate", "control", "warmup"), "unknown arm")
    g = deepcopy(base)
    require(tuple(g[n]["inputs"]["steps"] for n in STAGES) == REFERENCE, "expected reference fixture")
    if option == "daily" and arm != "candidate":
        return g
    for nid, count in zip(STAGES, DAILY):
        g[nid]["inputs"]["steps"] = count
    if arm != "candidate" or option == "daily":
        return g
    key, value = option.split("=")
    k = g["2"]["inputs"]
    if key in AXES:
        g[STAGES[AXES.index(key)]]["inputs"]["steps"] = int(value)
    elif key == "sampler":
        k["sampler_name"] = value
    elif key == "turbo":
        k.update(steps=int(value), cfg=1.0)
    elif key == "cfg":
        k["cfg"] = float(value)
    elif key == "scheduler":
        k["scheduler"] = value
    else:
        g[STAGES[AXES.index(key.split("-")[0])]]["inputs"]["denoise"] = float(value)
    return g


def analyze(folder):
    from paired_report import exclusion, workload
    from recover_dm import check_image, verify_sampling
    from workflow_audit import problems
    import re

    spec = json.loads((folder / "study.json").read_bytes())
    graph = json.loads((folder / "graph.json").read_bytes())
    require(not problems(graph), "conditioning")
    order = plan(spec["seeds"], spec["option"])
    rows = [json.loads(line) for line in (folder / "data.jsonl").read_text().splitlines()]
    log = (folder / "server.log").read_text(errors="replace")
    parts = log.split("got prompt")[1:]
    require(len(order) == len(rows) == len(parts), "incomplete screen")
    require("Anima prepared for dynamic VRAM" in log, "missing DynamicVRAM evidence")
    by_seed = {}
    for i, ((arm, seed), row, part) in enumerate(zip(order, rows, parts)):
        require((arm, seed, i == 0) == (row["arm"], row["seed"], row["warmup"]), "order")
        require(row["status"] == "success" and row["profile"] == folder.name, "incorrect profile")
        require(all(row["nodes"].get(k, 0)>0 for k in (*STAGES,"7","19","40")), "cached node")
        g = configure(graph, spec["option"], arm)
        for n in g.values():
            if "seed" in n["inputs"]:
                n["inputs"]["seed"] = seed
        require(check_image(folder / arm / f"s{seed}_n40.png", (3328, 4864), g) == row["sha256"], "PNG mismatch")
        require(verify_sampling(part, g) == [row["face"],row["eye"]], "incomplete refinement")
        server = re.findall(r"Prompt executed in ([\d.]+) seconds", part)
        require(len(server)==1, "ambiguous server time")
        row["server_s"] = float(server[0])
        if i:
            by_seed.setdefault(seed, {})[arm] = row
    groups, excluded = {}, {}
    for seed, pair in by_seed.items():
        a, b = pair["control"], pair["candidate"]
        reason = exclusion(a, b)
        if reason:
            excluded[seed] = reason
            continue
        faces, eyes = workload(a)
        key = f"faces={faces},eyes={eyes}"
        groups.setdefault(key, []).append({"seed": seed, "change_s": b["total"]-a["total"]})
    for key, pairs in list(groups.items()):
        groups[key] = dict(pairs=pairs, median_change_s=median(p["change_s"] for p in pairs))
    return dict(study=spec, groups=groups, excluded=excluded, rows=rows, quality="unreviewed E3")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(analyze(parser.parse_args().folder), indent=2))
