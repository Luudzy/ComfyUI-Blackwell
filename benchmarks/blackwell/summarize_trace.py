"""Summarize duration and bandwidth events from a PyTorch Chrome trace."""

import collections
import json
import pathlib
import sys
path = pathlib.Path(sys.argv[1])
trace = json.loads(path.read_text(encoding="utf-8"))
parents = {event["args"]["External id"]: event["name"] for event in trace["traceEvents"]
           if event.get("cat") == "cpu_op" and "External id" in event.get("args", {})}
counts = collections.Counter()
dur = collections.Counter()
kernel = collections.Counter()
memcpy = collections.Counter()
memcpy_bytes = collections.Counter()
kernel_groups = collections.Counter()
runtime_sync = collections.Counter()
sync_cpu_ops = collections.Counter()
ranges = []
graph_events = collections.Counter()
for e in trace["traceEvents"]:
    cat = e.get("cat")
    name = e.get("name", "")
    dt = e.get("dur", 0)
    if not cat or not dt:
        continue
    counts[cat] += 1
    dur[cat] += dt
    if cat in ("cuda_runtime", "cuda_driver") and "graph" in name.lower():
        graph_events[name] += 1
    if cat == "kernel":
        kernel[name] += dt
        ranges.append((e["ts"], e["ts"] + dt))
        lower = name.lower()
        group = ("attention" if any(term in lower for term in ("flash", "fmha", "attention", "cudnn_sdpa"))
                 else "gemm" if any(term in lower for term in ("gemm", "gemv", "xmma"))
                 else "rope" if "rope" in lower else "other")
        kernel_groups[group] += dt
    elif cat == "gpu_memcpy":
        ranges.append((e["ts"], e["ts"] + dt))
        memcpy[name] += dt
        memcpy_bytes[name] += e.get("args", {}).get("bytes", 0)
    elif cat.startswith("cuda_") and "synchron" in name.lower():
        runtime_sync[name] += dt
        parent = parents.get(e.get("args", {}).get("External id"), "unattributed")
        sync_cpu_ops[parent] += dt
covered = 0
end = float("-inf")
for begin, finish in sorted(ranges):
    covered += max(0, finish - max(begin, end))
    end = max(end, finish)
report = {
    "events": dict(counts), "category_sum_ms": {key: value / 1000 for key, value in dur.items()},
    "gpu_kernel_copy_union_ms": covered / 1000,
    "kernel_groups_ms": {key: value / 1000 for key,value in kernel_groups.items()},
    "top_kernels_ms": {key: value / 1000 for key, value in kernel.most_common(12)},
    "gpu_memcpy_ms": {key: value / 1000 for key, value in memcpy.items()},
    "gpu_memcpy_bytes": dict(memcpy_bytes),
    "cuda_graph_api_calls": dict(graph_events),
    "runtime_sync_ms": {key: value / 1000 for key, value in runtime_sync.items()},
    "runtime_sync_by_cpu_op_ms": {key: value / 1000 for key, value in sync_cpu_ops.most_common(20)},
}
print(json.dumps(report, indent=2))
