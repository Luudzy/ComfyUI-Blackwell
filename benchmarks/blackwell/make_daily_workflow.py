"""Convert a saved UI workflow to API format for benchmarking, with prompts and LoRA names supplied on the command line.

The UI file stays outside the repository; only the structure (node types, links, numeric widgets) is used. Text prompts
are replaced by neutral ones and LoRA file names by --lora entries, so nothing private ends up in the output.
Runs on CPU only (the GPU is hidden) and can be used while the GPU is busy.

Usage: python make_daily_workflow.py <ui.json> <out_api.json> [--lora name:strength_model[:strength_clip] ...] [--unet file] [--seed N]
--lora entries are assigned to the LoraLoader nodes in ascending node-id order, which is not always the chain order.
"""
import argparse
import asyncio
import json
import os
import sys
import types

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comfy_flags import init_flags  # noqa: E402

init_flags("--cpu")
import nodes  # noqa: E402
import server  # noqa: E402
from aiohttp import web  # noqa: E402

# custom nodes register HTTP routes at import; a stub is enough because no server runs here
server.PromptServer.instance = types.SimpleNamespace(routes=web.RouteTableDef(), send_sync=lambda *a, **k: None, add_on_prompt_handler=lambda *a, **k: None,
                                                     app=web.Application(), supports=[], client_id=None)
PASSTHROUGH = ("PreviewImage",)  # dropped from the API graph; consumers are rewired to the node feeding them
WIDGET_TYPES = ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO")
NEUTRAL = {"positive": "masterpiece, best quality, anime illustration, one girl, looking at the viewer, soft light, detailed background",
           "negative": "worst quality, low quality, blurry, jpeg artifacts"}


def widget_names(cls):
    spec = cls.INPUT_TYPES()
    names = []
    for group in ("required", "optional"):
        for name, v in spec.get(group, {}).items():
            t = v[0]
            if isinstance(t, list) or t in WIDGET_TYPES or (isinstance(t, str) and t not in ("MODEL", "CLIP", "VAE", "IMAGE", "LATENT", "CONDITIONING", "MASK")
                                                            and len(v) > 1 and isinstance(v[1], dict) and "default" in v[1]):
                names.append(name)
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ui")
    ap.add_argument("out")
    ap.add_argument("--lora", action="append", default=[])
    ap.add_argument("--unet", default=None)
    ap.add_argument("--seed", type=int, default=301)
    ap.add_argument("--prompt", default=NEUTRAL["positive"])
    a = ap.parse_args()
    asyncio.run(nodes.init_extra_nodes(init_custom_nodes=True))
    ui = json.load(open(a.ui, encoding="utf-8"))
    links = {l[0]: l for l in ui["links"]}
    loras = [x.split(":") for x in a.lora]
    api, lora_i, text_i = {}, 0, 0
    nodes_by_id = {n["id"]: n for n in ui["nodes"]}

    def source(link_id):
        l = links[link_id]
        n = nodes_by_id[l[1]]
        while n["type"] in PASSTHROUGH and n.get("inputs") and n["inputs"][0].get("link") is not None:
            l = links[n["inputs"][0]["link"]]
            n = nodes_by_id[l[1]]
        return [str(l[1]), l[2]]
    for n in sorted(ui["nodes"], key=lambda n: n["id"]):
        t = n["type"]
        if n.get("mode", 0) in (2, 4) or t in (*PASSTHROUGH, "PrimitiveString", "Note", "MarkdownNote"):
            continue
        cls = nodes.NODE_CLASS_MAPPINGS[t]
        inputs, wv = {}, list(n.get("widgets_values", []))
        linked = {i["name"] for i in n.get("inputs", []) if i.get("link") is not None}
        for i in n.get("inputs", []):
            if i.get("link") is not None:
                inputs[i["name"]] = source(i["link"])
        k = 0
        for name in widget_names(cls):
            if name in linked:
                continue
            inputs[name] = wv[k]
            k += 1
            if name in ("seed", "noise_seed") and k < len(wv) and wv[k] in ("randomize", "fixed", "increment", "decrement"):
                k += 1
        if t == "SaveImageAdvanced":  # V3 dynamic combo: UI widgets are [prefix, format, *options of that format]
            inputs["filename_prefix"] = "bw"
            inputs["format"] = wv[1]
            inputs["format.bit_depth"], inputs["format.input_color_space"], inputs["format.channels"] = wv[2], wv[3], wv[4]
        if t == "LoraLoader":
            name, sm, sc = (loras[lora_i] + ["1", "1"])[:3] if lora_i < len(loras) else (None, 0, 0)
            lora_i += 1
            inputs.update(lora_name=name, strength_model=float(sm), strength_clip=float(sc))
        if t == "CLIPTextEncode":
            inputs["text"] = a.prompt if text_i == 0 else NEUTRAL["negative"]
            text_i += 1
        if a.unet and t in ("AnimaBoosterLoader", "UNETLoader"):
            inputs["unet_name" if "unet_name" in inputs else next(k2 for k2 in inputs if "name" in k2)] = a.unet
        for sk in ("seed", "noise_seed"):
            if sk in inputs:
                inputs[sk] = a.seed
        api[str(n["id"])] = {"class_type": t, "inputs": inputs}
    for nid, node in list(api.items()):
        node["inputs"] = {k: v for k, v in node["inputs"].items() if not (isinstance(v, list) and len(v) == 2 and v[0] not in api)}
        if node["class_type"] == "LoraLoader" and node["inputs"].get("lora_name") is None:
            raise SystemExit("pass one --lora per LoraLoader in the workflow (use strength 0 to disable)")
    json.dump(api, open(a.out, "w"), indent=1)
    print(len(api), "nodes written")


if __name__ == "__main__":
    main()
