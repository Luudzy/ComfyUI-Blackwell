"""Read-only recovery of recorded detector experiments. No inference or image export."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from PIL import Image


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_sampling(log, graph):
    k, face, eye = (graph[nid]["inputs"]["steps"] for nid in ("2", "24", "44"))
    require(all(type(n) is int and n > 0 for n in (k, face, eye)), "invalid step count")
    head = re.split(r"0: \d+x\d+ .*?, [\d.]+ms", log, maxsplit=1)[0]
    require(re.search(rf"(?<!\d){k}/{k}(?!\d)", head), "incomplete KSampler")
    return stages(log, (face, eye))


def stages(log, detail_steps=(24, 16)):
    # Each completed Impact crop emits one decode. The last tqdm line may be duplicated.
    detections = list(re.finditer(r"0: \d+x\d+ (.*?), [\d.]+ms", log))
    require(len(detections) == 2, "expected face and eye detector output")
    stages = []
    for i, (det, steps) in enumerate(zip(detections, detail_steps)):
        section = log[det.end():detections[i + 1].start() if i == 0 else None]
        crops = re.findall(r"segment upscale for .*? -> \((\d+), (\d+)\)", section)
        count = section.count("[Impact Pack] vae decoded")
        require(count == len(crops), f"crop/decode mismatch: {count} vs {crops}")
        for crop in section.split("segment upscale for ")[1:]:
            progress = crop.split("[Impact Pack] vae decoded", 1)[0]
            require(re.search(rf"(?<!\d){steps}/{steps}(?!\d)", progress), "missing final sampling step")
        stages.append({"detector": det.group(1), "refined": count, "crops": [[int(x), int(y)] for x, y in crops]})
    return stages


def check_image(path, expected, graph):
    with Image.open(path) as image:
        require(image.format == "PNG" and image.size == expected, str(path))
        require(json.loads(image.info["prompt"]) == graph, f"graph or seed mismatch: {path}")
        image.verify()
    with Image.open(path) as image:
        image.load()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recover(root, number, variants, seeds):
    log = (root / f"server{number}.log").read_text(errors="replace")
    prompts = log.split("got prompt")[1:]
    require(len(prompts) == 1 + len(variants) * len(seeds), "unexpected prompt count")
    require(not re.search(r"Traceback|!!! Exception|execution_error|\[ERROR\]", log), "server error")
    rows = []
    jobs = [("warm", next(iter(variants.values())), [399])]
    jobs += [(name, wf, seeds) for name, wf in variants.items()]
    for name, wf, order in jobs:
        graph = json.loads((root / f"{wf}.json").read_bytes())
        k = graph["2"]["inputs"]
        pos = graph[k["positive"][0]]["inputs"]["text"]
        neg = graph[k["negative"][0]]["inputs"]["text"]
        require(all((graph[i]["inputs"][r] == k[r]) for i in ("24", "44") for r in ("positive", "negative")), "inconsistent roles")
        require(sorted([pos.startswith("worst quality,"), neg.startswith("worst quality,")]) == [False, True], "unknown prompt pair")
        timing = f"warm{number}" if name == "warm" else f"run{number}_{name}"
        data = [json.loads(line) for line in (root / f"{timing}.log").read_text().splitlines()]
        folder = root / f"out{number}_{name}"
        require(len(list(folder.glob("*.png"))) == 3 * len(order), str(folder))
        require([r["seed"] for r in data] == order, str(timing))
        for record in data:
            seed = record["seed"]
            section = prompts[len(rows)]
            completed = re.findall(r"Prompt executed in ([\d.]+) seconds", section)
            require(len(completed) == 1 and "30/30" in section, f"incomplete prompt {name} {seed}")
            require(0 < float(completed[0]) <= record["total"] + 0.1, f"inconsistent timing {name} {seed}")
            require(all(record["nodes"].get(n, 0) > 0 for n in ("2:KSampler", "19:ImageUpscaleWithModel", "40:SaveImageAdvanced")), "cached workload")
            for node in graph.values():
                if "seed" in node["inputs"]:
                    node["inputs"]["seed"] = seed
            hashes = {n: check_image(folder / f"s{seed}_n{n}.png", size, graph)
                      for n, size in (("40", (3328, 4864)), ("91", (832, 1216)), ("92", (832, 1216)))}
            face, eye = stages(section)
            rows.append(dict(record, variant=name, inverted=pos.startswith("worst quality,"), sha256=hashes,
                             server_seconds=float(completed[0]), face=face, eye=eye))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps({
        "run2": recover(args.root, 2, {k: "wf2_" + k for k in ("base", "tcKF", "tcKF_e30", "tc20_25_e30")}, list(range(431, 439))),
        "run4": recover(args.root, 4, {k: "fx_" + k for k in ("base", "tcKF", "tc20_25")}, [415, 421, *range(441, 449)]),
    }, indent=2))
