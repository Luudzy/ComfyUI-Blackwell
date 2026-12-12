"""Prints the Claude quota decision from .blackwell-runs/quota.json: OK, PREPARE (>=75%), HANDOFF (>=85% or weekly >=90%) or UNKNOWN
(missing or older than 15 minutes; percentages are never invented). Exit codes: 0 OK, 1 PREPARE, 2 HANDOFF, 3 UNKNOWN."""
import json
import os
import sys
import time

p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".blackwell-runs", "quota.json")
try:
    q = json.load(open(p))
except (OSError, ValueError):
    print("UNKNOWN no quota file")
    sys.exit(3)
stamp = q.get("ts") if isinstance(q, dict) else None
if not isinstance(stamp, (int, float)) or stamp > time.time():
    print("UNKNOWN invalid quota timestamp")
    sys.exit(3)
age = time.time() - stamp
if age > 900:
    print(f"UNKNOWN quota file is {age / 60:.0f} min old")
    sys.exit(3)
f5, d7 = ((q.get(window) or {}).get("used_percentage") for window in ("five_hour", "seven_day"))
if any(type(value) not in (int, float) or not 0 <= value <= 100 for value in (f5, d7)):
    print("UNKNOWN incomplete quota data")
    sys.exit(3)
state, code = ("HANDOFF", 2) if f5 >= 85 or d7 >= 90 else ("PREPARE", 1) if f5 >= 75 or d7 >= 80 else ("OK", 0)
print(f"{state} five_hour={f5}% seven_day={d7}% resets_at={q['five_hour'].get('resets_at')}")
sys.exit(code)
