import asyncio, json, sys, time, uuid, statistics, collections
import aiohttp

async def main():
    base, path, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    wf = json.load(open(path))
    for n in wf.values():
        if isinstance(n["inputs"].get("seed"), int):
            n["inputs"]["seed"] = seed
    cid = uuid.uuid4().hex
    lat, counts, sizes, phases = [], collections.Counter(), collections.Counter(), []
    done = asyncio.Event()
    cur = {"node": None}

    async def poll(s):
        while not done.is_set():
            t = time.perf_counter()
            async with s.get(f"{base}/system_stats") as r:
                await r.read()
            lat.append((t, (time.perf_counter() - t) * 1000, cur["node"]))
            await asyncio.sleep(0.05)

    async with aiohttp.ClientSession() as s:
        async with s.ws_connect(f"{base}/ws?clientId={cid}", max_msg_size=0) as ws:
            poller = asyncio.create_task(poll(s))
            t0 = time.perf_counter()
            async with s.post(f"{base}/prompt", json={"prompt": wf, "client_id": cid}) as r:
                pid = (await r.json())["prompt_id"]
            while True:
                m = await ws.receive()
                if m.type == aiohttp.WSMsgType.BINARY:
                    counts["binary_preview"] += 1
                    sizes["binary_preview"] += len(m.data)
                    continue
                if m.type != aiohttp.WSMsgType.TEXT:
                    continue
                d = json.loads(m.data)
                counts[d["type"]] += 1
                sizes[d["type"]] += len(m.data)
                if d["type"] == "executing" and d["data"].get("prompt_id") == pid:
                    cur["node"] = d["data"]["node"]
                    if cur["node"] is None:
                        break
            total = time.perf_counter() - t0
            done.set()
            await poller
    ms = sorted(x[1] for x in lat)
    by = collections.defaultdict(list)
    for _, l, n in lat:
        by[wf[n]["class_type"] + ":" + n if n in wf else str(n)].append(l)
    print(json.dumps({"total": round(total, 1), "polls": len(ms), "p50_ms": round(statistics.median(ms), 1), "p95_ms": round(ms[int(len(ms) * .95)], 1), "max_ms": round(ms[-1], 1),
                      "ws_counts": dict(counts), "ws_kb": {k: round(v / 1024, 1) for k, v in sizes.items()},
                      "worst_by_node": {k: round(max(v), 0) for k, v in sorted(by.items(), key=lambda kv: -max(kv[1]))[:5]}}))

asyncio.run(main())
