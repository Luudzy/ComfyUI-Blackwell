"""Local protocol fixture for disconnection, latest-value previews and cancellation. No models."""
import asyncio
import io
import json
from pathlib import Path
import struct
import tempfile

from aiohttp import web
from PIL import Image


async def case(path, mode):
    state = dict(sockets=[], jobs=[], cancelled=[], history={})
    routes = web.RouteTableDef()
    image = io.BytesIO()
    Image.new("RGB", (16, 9), "#46356e").save(image, format="PNG")
    png = image.getvalue()

    @routes.get("/ws")
    async def socket(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        state["sockets"].append(request.query["clientId"])
        state["ws"] = ws
        await ws.send_json({"type": "status", "data": {"status": {"exec_info": {"queue_remaining": 1}}}})
        async for _ in ws:
            pass
        return ws

    @routes.get("/object_info")
    async def metadata(request):
        return web.json_response({"SaveImage": {"input": {"required": {}}}})

    @routes.get("/history")
    @routes.get("/history/{key}")
    async def history(request):
        return web.json_response(state["history"])

    @routes.get("/view")
    async def result(request):
        assert request.query["filename"] == "output.png"
        return web.Response(body=png, content_type="image/png")

    @routes.get("/queue")
    async def queue(request):
        return web.json_response({"queue_running": [], "queue_pending": []})

    @routes.post("/api/jobs/{key}/cancel")
    async def cancel(request):
        key = request.match_info["key"]
        assert key == state["jobs"][0]
        state["cancelled"].append(key)
        return web.json_response({"cancelled": True})

    async def stream(key):
        ws = state["ws"]
        for i in range(500):
            await ws.send_json({"type": "progress", "data": {"node": "a", "prompt_id": key, "value": i, "max": 500}})
        if mode == "error":
            await ws.send_json({"type": "execution_error", "data": {"node_id": 4, "prompt_id": key}})
            return
        if mode == "burst":
            for _ in range(500):
                await ws.send_bytes(struct.pack(">II", 1, 2)+png)
            last = io.BytesIO()
            Image.new("RGB", (23, 11), "#716045").save(last, format="PNG")
            meta = json.dumps({"prompt_id": key}).encode()
            await ws.send_bytes(struct.pack(">II", 4, len(meta))+meta+last.getvalue())
        else:
            await ws.send_bytes(struct.pack(">II", 1, 2)+png)
        await asyncio.sleep(0.35)
        await ws.send_json({"type": "executing", "data": {"node": None, "prompt_id": "not-the-current-job"}})
        state["history"][key] = {"status": {"completed": True, "status_str": "success"},
                                 "outputs": {"save": {"images": [{"filename": "output.png", "type": "output", "subfolder": ""}]}}}
        if mode == "burst":
            await ws.send_json({"type": "executing", "data": {"node": None, "prompt_id": key}})
        else:
            await ws.close()

    @routes.post("/prompt")
    async def submit(request):
        body = await request.json()
        key = body["prompt_id"]
        assert body["client_id"] == state["sockets"][0]
        state["jobs"].append(key)
        if mode != "cancel":
            state["task"] = asyncio.create_task(stream(key))
        return web.json_response({"prompt_id": key})

    app = web.Application()
    app.add_routes(routes)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        args = ["target/debug/blackwell-native.exe", "--probe", "--port", str(runner.addresses[0][1]),
                "--workflow", str(path), "--enqueue"]
        if mode == "cancel":
            args.append("--cancel")
        client = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(client.communicate(), timeout=15)
        finally:
            if client.returncode is None:
                client.kill()
                await client.wait()
        assert len(state["jobs"]) == 1
        if mode == "disconnect":
            assert client.returncode == 0 and b"preview=16x9" in out and b"result=16x9" in out, (out, err)
            assert len(state["sockets"]) == 2 and len(set(state["sockets"])) == 1
            assert b"success=true" in out and b"retry=1" in out
        elif mode == "burst":
            assert client.returncode == 0 and b"preview=23x11" in out and b"result=16x9" in out, (out, err)
            assert out.count(b"preview=") < 10 and out.count(b"success=true") == 1
        elif mode == "cancel":
            assert client.returncode == 0 and b"cancel=acknowledged" in out and b"success=false" in out, (out, err)
            assert state["cancelled"] == state["jobs"]
        else:
            assert client.returncode != 0 and b"execution_error" in err and b"success=true" not in out
        print(mode, "passed")
    finally:
        if "task" in state:
            await state["task"]
        await runner.cleanup()


async def main():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "prompt.json"
        path.write_text(json.dumps({"save": {"class_type": "SaveImage", "inputs": {}}}))
        for mode in ("disconnect", "cancel", "error", "burst"):
            await case(path, mode)


if __name__ == "__main__":
    asyncio.run(main())
