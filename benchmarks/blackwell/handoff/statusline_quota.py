"""Claude Code statusline wrapper: stores only the official rate_limits fields (with a timestamp) in .blackwell-runs/quota.json
and prints a short status line. No tokens, cookies or endpoints are read."""
import json
import os
import sys
import time

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".blackwell-runs", "quota.json")
try:
    data = json.load(sys.stdin)
except ValueError:
    data = {}
limits = data.get("rate_limits") or {}
rec = {"ts": time.time()}
for win in ("five_hour", "seven_day"):
    w = limits.get(win) or {}
    rec[win] = {"used_percentage": w.get("used_percentage"), "resets_at": w.get("resets_at")}
if any(rec[w]["used_percentage"] is not None for w in ("five_hour", "seven_day")):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT + ".tmp", "w") as f:
        json.dump(rec, f)
    os.replace(OUT + ".tmp", OUT)
m = (data.get("model") or {}).get("display_name", "")
f5, d7 = rec["five_hour"]["used_percentage"], rec["seven_day"]["used_percentage"]
print(f"{m} | 5h: {'?' if f5 is None else round(f5)}% | 7d: {'?' if d7 is None else round(d7)}%")
