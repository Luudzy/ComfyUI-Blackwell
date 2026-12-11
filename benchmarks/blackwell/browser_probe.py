import asyncio, json, subprocess, sys, tempfile, time, urllib.request
import aiohttp

BROWSER = r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe"
PORT = 9333

JS_INSTALL = """
window.__frames = []; window.__long = [];
let last = performance.now();
(function tick(t){ window.__frames.push(t - last); last = t; requestAnimationFrame(tick); })(performance.now());
new PerformanceObserver(l => l.getEntries().forEach(e => window.__long.push(e.duration))).observe({entryTypes: ['longtask']});
true
"""

async def main():
    base, path, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    wf = json.load(open(path))
    for n in wf.values():
        if isinstance(n["inputs"].get("seed"), int):
            n["inputs"]["seed"] = seed
    prof = tempfile.mkdtemp()
    proc = subprocess.Popen([BROWSER, *([] if len(sys.argv) > 4 and sys.argv[4] == "gpu" else ["--headless=new"]), f"--remote-debugging-port={PORT}", f"--user-data-dir={prof}", "--window-size=1600,900", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
                break
            except Exception:
                time.sleep(0.2)
        ws_url = next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"]
        async with aiohttp.ClientSession() as s, s.ws_connect(ws_url, max_msg_size=0) as ws:
            mid = 0
            async def call(method, **params):
                nonlocal mid
                mid += 1
                await ws.send_json({"id": mid, "method": method, "params": params})
                while True:
                    m = json.loads((await ws.receive()).data)
                    if m.get("id") == mid:
                        return m.get("result", m)
            async def ev(expr, wait=False):
                r = await call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=wait)
                return r.get("result", {}).get("value")
            await call("Page.enable"); await call("Performance.enable")
            await call("Page.navigate", url=base)
            for _ in range(100):
                await asyncio.sleep(0.5)
                if await ev("!!(window.app && app.graph && app.graph._nodes)"):
                    break
            await asyncio.sleep(2)
            await ev(JS_INSTALL)
            await ev("(async () => { await app.loadApiJson(" + json.dumps(wf) + ", 'bench.json'); return true })()", wait=True)
            m0 = {x["name"]: x["value"] for x in (await call("Performance.getMetrics"))["metrics"]}
            t0 = time.time()
            await ev("app.queuePrompt(0, 1); true")
            while True:
                await asyncio.sleep(1)
                if time.time() - t0 > 20 and await ev("document.querySelector('.p-progressbar, .comfy-progress') === null && !(app.runningNodeId)"):
                    break
                if time.time() - t0 > 150:
                    break
            m1 = {x["name"]: x["value"] for x in (await call("Performance.getMetrics"))["metrics"]}
            frames = await ev("window.__frames.slice(1)")
            longt = await ev("window.__long")
            frames.sort()
            print(json.dumps({"seconds": round(time.time() - t0, 1), "frames": len(frames), "frame_p50_ms": round(frames[len(frames)//2], 1), "frame_p95_ms": round(frames[int(len(frames)*.95)], 1), "frame_max_ms": round(frames[-1], 1),
                              "longtasks": len(longt), "longtask_total_ms": round(sum(longt)), "longtask_max_ms": round(max(longt or [0])),
                              "script_s": round(m1["ScriptDuration"] - m0["ScriptDuration"], 2), "layout_s": round(m1["LayoutDuration"] - m0["LayoutDuration"], 2), "task_s": round(m1["TaskDuration"] - m0["TaskDuration"], 2), "js_heap_mb": round(m1["JSHeapUsedSize"] / 1e6)}))
    finally:
        proc.terminate()

asyncio.run(main())
