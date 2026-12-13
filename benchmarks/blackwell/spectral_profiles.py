"""Isolated, single-factor KSampler experiments over the daily PNG1 control."""
import re

from recover_dm import require

MODES = {"SPEC_HEAD": "hidden", "SPEC_OUT": "output", "SPEC_H8": "hidden8", "SPEC_O8": "output8",
         "SPEC_TRACE": "teacher", "SPEED50": "dct50", "SPEED75": "dct75"}
PROFILES = (*MODES, "PCACHE_K", "TEA_K", "VAE2D", "W8QKV")


def install(graph, profile):
    require("v4-k" not in graph, "V4 node exists")
    k = graph["2"]["inputs"]
    require(k["sampler_name"] == "euler_ancestral" and k["denoise"] == 1, "require Euler ancestral txt2img")
    graph["40"]["inputs"]["format.compression_level"] = 1
    if profile == "VAE2D":
        require("spatial" not in graph, "VAE node collision")
        source = graph["7"]["inputs"]["vae"]
        graph["spatial"] = dict(class_type="BlackwellSpatialVAE", inputs={"vae": source})
        for node in ("7", "24", "44"):
            require(graph[node]["inputs"]["vae"] == source, "different VAEs")
            graph[node]["inputs"]["vae"] = ["spatial", 0]
        return
    params = {"model": k["model"]}
    if profile == "W8QKV":
        kind = "BlackwellQKVStudy"
    elif profile == "PCACHE_K":
        kind = "BlackwellPredictiveStepCache"
        params.update(threshold=0.20, mode="hold", early_factor=0.4, late_factor=1.8, budget=1.2, telemetry=True)
    elif profile == "TEA_K":
        kind = "AnimaTeaCache"
        params.update(threshold=0.20, teacache_version="v1 (Legacy Fast)", adaptive_mode=True,
                      early_steps_factor=0.4, late_steps_factor=1.8, start_percent=0, end_percent=1, cache_device="cuda")
    else:
        kind = "BlackwellSpectral"
        params.update(strategy=MODES[profile])
    graph["v4-k"] = dict(class_type=kind, inputs=params)
    k["model"] = ["v4-k", 0]


def dispatch(section, graph, profile):
    n = graph["2"]["inputs"]["steps"]
    if profile == "W8QKV":
        calls = re.findall(r"Blackwell W8 calls=(\d+) packs=(\d+) bypass=(\d+) bytes=(\d+)", section)
        require(len(calls) == 1, "missing W8 dispatch")
        full, packs, bypass, size = map(int, calls[0])
        require(full == n and packs == 1 and not bypass and size > 0, "unexpected W8 fallback or repack")
        return dict(full=full, packs=packs, weight_bytes=size)
    if profile == "VAE2D":
        encodes = section.count("Blackwell spatial VAE encoder.conv1")
        decodes = section.count("Blackwell spatial VAE decoder.conv1")
        require(decodes == encodes + 1 and decodes > 0, "unexpected single-frame VAE dispatch")
        return dict(encodes=encodes, decodes=decodes)
    if profile == "PCACHE_K":
        calls = re.findall(r"Blackwell V2 steps=(\d+) full=(\d+) reused=(\d+)", section)
        require(len(calls) == 1, "missing predictive cache")
        steps, full, skipped = map(int, calls[0])
        require(n == steps == full + skipped, "cache call count")
        return dict(full=full, skipped=skipped)
    if profile == "TEA_K":
        require(graph["v4-k"]["class_type"] == "AnimaTeaCache", "missing TeaCache node")
        return dict(full=None, skipped=None)
    if profile == "SPEC_TRACE":
        totals = re.findall(r"Blackwell Spectrum mode=teacher degree=6 full=(\d+) predicted=- resets=0 bytes=(\d+)",
                            section)
        require(len(totals) == 1 and int(totals[0][0]) == n and 0 < int(totals[0][1]) <= 384 << 20,
                "missing full teacher run")
        matches = re.findall(r"Blackwell teacher step=(\d+) output=([\d.]+) hidden=([\d.]+) hold=([\d.]+)", section)
        require([int(m[0]) for m in matches] == list(range(8, n)), "incomplete teacher errors")
        return dict(full=n, history_bytes=int(totals[0][1]),
                    relative_l2=[dict(step=int(i), output=float(a), hidden=float(b), hold=float(c))
                                 for i, a, b, c in matches])
    if profile.startswith("SPEC"):
        calls = re.findall(r"Blackwell Spectrum mode=(hidden|output) degree=(\d+) full=(\d+) predicted=([\d,-]+) "
                           r"resets=(\d+) bytes=(\d+)", section)
        require(len(calls) == 1, "missing Spectrum dispatch")
        mode, degree, full, steps, resets, size = calls[0]
        expected_degree = 8 if profile.endswith("8") else 6
        require(mode == MODES[profile].rstrip("8") and int(degree) == expected_degree, "wrong prediction")
        predicted = [] if steps == "-" else list(map(int, steps.split(",")))
        require(predicted == list(range(max(6, expected_degree + 2), n * 4 // 5, 2))
                and int(full) + len(predicted) == n and int(resets) == 0, "unexpected Spectrum trace")
        require(0 <= int(size) <= 384 << 20 and (not predicted or int(size) > 0), "invalid history")
        return dict(full=int(full), predicted=predicted, history_bytes=int(size))
    events = re.findall(r"Blackwell DCT scale=([\d.]+) low=(\d+) full=(\d+) sigma=([\d.]+) "
                        r"aligned=([\d.]+) evaluations=(\d+)/(\d+)", section)
    require(len(events) == 1, "missing DCT dispatch")
    scale, small, full, sigma, aligned, calls, total = map(float, events[0])
    require(scale == int(profile[-2:]) / 100 and 0 < small <= full and small + full == n == calls == total
            and 0 < sigma < aligned < 1, "unexpected progressive schedule")
    return dict(low=int(small), full=int(full), sigma=sigma, aligned=aligned)


def verify_w8_trace(section, cold):
    events = re.findall(r"Blackwell W8 trace rows=(\d+) events=(\d+) quant=(\d+) cutlass_i8=(\d+) l2=([\d.]+)",
                        section)
    require(len(events) == int(cold), "expected one cold trace and no warm profiler overhead")
    if events:
        rows, total, quant, gemms, error = events[0]
        require((int(rows), int(total), int(quant), int(gemms)) == (7904, 2, 1, 1)
                and 0 <= float(error) < 1, "unverified Kitchen W8A8 kernel")
        return dict(rows=int(rows), quant=1, cutlass_i8=1, relative_l2=float(error))
