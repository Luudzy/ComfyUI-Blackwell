import subprocess, sys, time, psutil

pid, duration = int(sys.argv[1]), float(sys.argv[2])
p = psutil.Process(pid)
end = time.time() + duration
while time.time() < end:
    vram = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    print(f"{time.strftime('%H:%M:%S')} rss_mb={p.memory_info().rss // 2**20} vram_used_mb={vram}", flush=True)
    time.sleep(5)
