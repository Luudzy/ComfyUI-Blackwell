import asyncio, json, sys, time, uuid, aiohttp
from workflow_audit import problems

async def run(base, wf, seed, outdir=None, trace=None):
    if trace is None:
        trace = {}
    if errors := problems(wf):
        raise ValueError(", ".join(errors))
    wf = json.loads(json.dumps(wf))
    for n in wf.values():
        if "seed" in n["inputs"] and isinstance(n["inputs"]["seed"], int):
            n["inputs"]["seed"] = seed
    cid = uuid.uuid4().hex
    async with aiohttp.ClientSession(raise_for_status=True) as s:
        async with s.ws_connect(f"{base}/ws?clientId={cid}") as ws:
            t0 = time.perf_counter()
            trace["start_unix_s"] = time.time()
            async with s.post(f"{base}/prompt", json={"prompt": wf, "client_id": cid}) as r:
                pid = (await r.json())["prompt_id"]
            trace["accepted_s"] = time.perf_counter() - t0
            times, cur, tc = {}, None, t0
            while True:
                m = await ws.receive()
                if m.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    raise ConnectionError(f"lost connection to prompt {pid}")
                if m.type != aiohttp.WSMsgType.TEXT:
                    continue
                d = json.loads(m.data)
                if d["type"] in ("execution_start", "execution_success") and d["data"].get("prompt_id") == pid:
                    trace[d["type"] + "_s"] = time.perf_counter() - t0
                    trace[d["type"] + "_server_ms"] = d["data"].get("timestamp")
                if d["type"] == "executing" and d["data"].get("prompt_id") == pid:
                    now = time.perf_counter()
                    if cur is not None:
                        times[cur] = times.get(cur, 0) + now - tc
                    cur, tc = d["data"]["node"], now
                    if cur is None:
                        break
                elif d["type"] in ("execution_error", "execution_interrupted") and d["data"].get("prompt_id") == pid:
                    raise RuntimeError(f"{pid}: {d['type']} at {d['data'].get('node_id')}")
            total = time.perf_counter() - t0
            trace["finished_s"] = total
            if outdir:
                async with s.get(f"{base}/history/{pid}") as r:
                    entry = (await r.json())[pid]
                    if not entry["status"]["completed"] or entry["status"]["status_str"] != "success":
                        raise RuntimeError(f"prompt {pid} incomplete")
                    outs = entry["outputs"]
                trace["history_s"] = time.perf_counter() - t0
                for nid, o in outs.items():
                    for im in o.get("images", []):
                        async with s.get(f"{base}/view", params={"filename": im["filename"], "subfolder": im["subfolder"], "type": im["type"]}) as r:
                            with open(f"{outdir}/s{seed}_n{nid}.png", "wb") as output:
                                output.write(await r.read())
                trace["copy_s"] = time.perf_counter() - t0
    return total, times

async def main():
    base, path, seeds = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
    outdir = sys.argv[4] if len(sys.argv) > 4 else None
    wf = json.load(open(path))
    if problems(wf):
        raise SystemExit("refusing to run: " + "; ".join(problems(wf)))
    for sd in seeds:
        total, times = await run(base, wf, sd, outdir)
        by = {k: round(v, 2) for k, v in sorted(times.items(), key=lambda kv: -kv[1]) if v > 0.2}
        print(json.dumps({"seed": sd, "total": round(total, 2), "nodes": {f"{k}:{wf[k]['class_type']}": v for k, v in by.items()}}), flush=True)

if __name__ == "__main__":
    asyncio.run(main())
