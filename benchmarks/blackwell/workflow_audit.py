"""Trace API conditioning links and sanitize generated benchmarks without printing prompt text."""
import json
import sys
from pathlib import Path

ROLES = ("positive", "negative")
NEGATIVE = "worst quality, low quality, blurry, jpeg artifacts"


def benchmark_png(widgets):
    """Decode the two known SaveImageAdvanced layouts, replacing the source filename."""
    if (len(widgets) not in (5, 6) or widgets[1] != "png" or widgets[2] not in ("8-bit", "16-bit")
            or widgets[3] != "sRGB" or widgets[-1] not in ("auto", "grayscale (1 channel)",
                                                         "RGB (3 channels)", "RGBA (4 channels)")):
        raise ValueError("unsupported SaveImageAdvanced PNG widgets")
    result = {"filename_prefix": "bw", "format": "png", "format.bit_depth": widgets[2],
              "format.input_color_space": widgets[3], "format.channels": widgets[-1]}
    if len(widgets) == 6:
        if type(widgets[4]) is not int or not -1 <= widgets[4] <= 9:
            raise ValueError("invalid PNG compression level")
        result["format.compression_level"] = widgets[4]
    return result


def ui_sources(ui):
    """Resolve both LiteGraph link encodings, including UI-only reroutes."""
    nodes = {str(n["id"]): n for n in ui["nodes"]}
    links = {}
    for link in ui["links"]:
        if isinstance(link, dict):
            key, src, slot = link["id"], link["origin_id"], link["origin_slot"]
        else:
            key, src, slot = link[:3]
        if str(key) in links:
            raise ValueError(f"duplicate link {key}")
        links[str(key)] = (str(src), slot)

    def source(link):
        seen = set()
        while str(link) in links:
            if str(link) in seen:
                raise ValueError("cycle in UI links")
            seen.add(str(link))
            nid, slot = links[str(link)]
            node = nodes[nid]
            if node["type"] not in ("Reroute", "PreviewImage") and node.get("mode") != 4:
                return [nid, slot]
            inputs = [i for i in node.get("inputs", []) if i.get("link") is not None]
            if node.get("mode") == 4:
                output = node["outputs"][slot]
                inputs = [i for i in inputs if i["type"] == output["type"]]
            if len(inputs) != 1:
                raise ValueError(f"ambiguous passthrough {nid}")
            link = inputs[0]["link"]
        raise ValueError(f"unknown UI link {link}")

    return source


def encoder_roles(api):
    """Trace conditioning only. Paired outputs preserve positive/negative slot identity."""
    api = {str(k): v for k, v in api.items()}
    roles = {}
    visited = set()

    def walk(ref, role, path):
        if not isinstance(ref, list) or len(ref) != 2 or type(ref[1]) is not int:
            raise ValueError(f"invalid {role} link")
        nid, slot = str(ref[0]), ref[1]
        if nid not in api or (nid, slot) in path:
            raise ValueError(f"missing node or cycle on {role} path at {nid}")
        key = (nid, slot, role)
        if key in visited:
            return
        node = api[nid]
        t, inputs = node["class_type"], node["inputs"]
        if t == "CLIPTextEncode":
            if slot != 0:
                raise ValueError(f"invalid encoder slot at {nid}")
            roles.setdefault(nid, set()).add(role)
        else:
            if all(name in inputs for name in ROLES):
                if slot not in (0, 1) or ROLES[slot] != role:
                    raise ValueError(f"crossed {role} output at {nid}")
                upstream = [inputs[role]]
            elif t == "Reroute":
                upstream = list(inputs.values())
            else:
                upstream = [v for name, v in inputs.items() if name.startswith("conditioning") and isinstance(v, list)]
            if not upstream or (slot != 0 and "positive" not in inputs):
                raise ValueError(f"unresolved {role} conditioning at {nid} ({t})")
            for link in upstream:
                walk(link, role, path | {(nid, slot)})
        visited.add(key)

    for nid, node in api.items():
        inputs = node["inputs"]
        for role in ROLES:
            if role in inputs:
                walk(inputs[role], role, set())
            elif node["class_type"] in ("KSampler", "KSamplerAdvanced", "FaceDetailer", "EyeDetailer"):
                raise ValueError(f"missing {role} on {nid}")
    return roles


def audit(api):
    try:
        roles = encoder_roles(api)
    except ValueError as exc:
        return [str(exc)]
    errors = []
    for nid, node in api.items():
        if node["class_type"] == "CLIPTextEncode" and len(roles.get(str(nid), ())) != 1:
            errors.append(f"ambiguous or unused CLIPTextEncode {nid}")
    return errors


def assign_prompts(api, positive, negative):
    errors = audit(api)
    if errors:
        raise SystemExit(", ".join(errors))
    roles = encoder_roles(api)
    for nid, node in api.items():
        if str(nid) in roles:
            node["inputs"]["text"] = positive if roles[str(nid)] == {"positive"} else negative


def problems(api):
    errors = audit(api)
    if errors:
        return errors
    roles = encoder_roles(api)
    for nid, node in api.items():
        if str(nid) not in roles:
            continue
        text = node["inputs"].get("text")
        if not isinstance(text, str):
            errors.append(f"expected literal benchmark text at {nid}")
        elif roles[str(nid)] == {"positive"} and text.strip().lower() == NEGATIVE:
            errors.append(f"benchmark negative wired as positive at {nid}")
    return errors


def fix_inverted(api):
    """Repair only an unambiguous known benchmark pair in memory."""
    if audit(api):
        return False
    roles = encoder_roles(api)
    pos, neg = ([n["inputs"] for k, n in api.items() if roles.get(str(k)) == {role}] for role in ROLES)
    if len(pos) == len(neg) == 1 and pos[0]["text"] == NEGATIVE and neg[0]["text"] != NEGATIVE:
        pos[0]["text"], neg[0]["text"] = neg[0]["text"], pos[0]["text"]
        return True
    return False


if __name__ == "__main__":
    bad = False
    for name in sys.argv[1:]:
        for error in problems(json.loads(Path(name).read_bytes())):
            print(f"{name}: {error}")
            bad = True
    sys.exit(int(bad))
