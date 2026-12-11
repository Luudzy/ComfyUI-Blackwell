import asyncio, json, sys, time, uuid, aiohttp

async def run(base, wf, seed, outdir=None):
    wf = json.loads(json.dumps(wf))
    for n in wf.values():
        if "seed" in n["inputs"] and isinstance(n["inputs"]["seed"], int):
            n["inputs"]["seed"] = seed
    cid = uuid.uuid4().hex
    async with aiohttp.ClientSession() as s:
        async with s.ws_connect(f"{base}/ws?clientId={cid}") as ws:
            t0 = time.perf_counter()
            async with s.post(f"{base}/prompt", json={"prompt": wf, "client_id": cid}) as r:
                pid = (await r.json())["prompt_id"]
            times, cur, tc = {}, None, t0
            while True:
                m = await ws.receive()
                if m.type != aiohttp.WSMsgType.TEXT:
                    continue
                d = json.loads(m.data)
                if d["type"] == "executing" and d["data"].get("prompt_id") == pid:
                    now = time.perf_counter()
                    if cur is not None:
                        times[cur] = times.get(cur, 0) + now - tc
                    cur, tc = d["data"]["node"], now
                    if cur is None:
                        break
                elif d["type"] == "execution_error":
                    raise RuntimeError(d["data"])
            total = time.perf_counter() - t0
            if outdir:
                async with s.get(f"{base}/history/{pid}") as r:
                    outs = (await r.json())[pid]["outputs"]
                for nid, o in outs.items():
                    for im in o.get("images", []):
                        async with s.get(f"{base}/view", params={"filename": im["filename"], "subfolder": im["subfolder"], "type": im["type"]}) as r:
                            open(f"{outdir}/s{seed}_n{nid}.png", "wb").write(await r.read())
    return total, times

async def main():
    base, path, seeds = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
    outdir = sys.argv[4] if len(sys.argv) > 4 else None
    wf = json.load(open(path))
    for sd in seeds:
        total, times = await run(base, wf, sd, outdir)
        by = {k: round(v, 2) for k, v in sorted(times.items(), key=lambda kv: -kv[1]) if v > 0.2}
        print(json.dumps({"seed": sd, "total": round(total, 2), "nodes": {f"{k}:{wf[k]['class_type']}": v for k, v in by.items()}}), flush=True)

asyncio.run(main())
