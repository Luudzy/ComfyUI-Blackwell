import sys, time, collections, psutil

duration = float(sys.argv[1])
procs = {}
usage = collections.defaultdict(list)
total = []
psutil.cpu_percent()
end = time.time() + duration
while time.time() < end:
    time.sleep(1)
    total.append(psutil.cpu_percent())
    for p in psutil.process_iter(["pid", "name"]):
        try:
            key = f"{p.info['name']}:{p.info['pid']}"
            usage[key].append(p.cpu_percent() / psutil.cpu_count())
        except psutil.Error:
            pass
top = sorted(usage.items(), key=lambda kv: -sum(kv[1]))[:6]
print("system cpu% mean", round(sum(total) / len(total), 1), "max", max(total))
for k, v in top:
    print(k, "mean", round(sum(v) / len(v), 1), "max", round(max(v), 1))
