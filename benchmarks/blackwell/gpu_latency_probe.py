import sys, time, statistics, torch

duration = float(sys.argv[1])
x = torch.randn(256, 256, device="cuda")
for _ in range(10):
    (x @ x).sum().item()
lat = []
end = time.perf_counter() + duration
while time.perf_counter() < end:
    t = time.perf_counter()
    (x @ x).sum().item()
    lat.append((time.perf_counter() - t) * 1000)
    time.sleep(0.01)
lat.sort()
print({"n": len(lat), "p50_ms": round(statistics.median(lat), 2), "p95_ms": round(lat[int(len(lat) * .95)], 2), "p99_ms": round(lat[int(len(lat) * .99)], 2), "max_ms": round(lat[-1], 1)})
