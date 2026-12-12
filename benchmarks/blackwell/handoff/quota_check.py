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
age = time.time() - q["ts"]
if age > 900:
    print(f"UNKNOWN quota file is {age / 60:.0f} min old")
    sys.exit(3)
f5, d7 = q["five_hour"]["used_percentage"] or 0, q["seven_day"]["used_percentage"] or 0
state, code = ("HANDOFF", 2) if f5 >= 85 or d7 >= 90 else ("PREPARE", 1) if f5 >= 75 or d7 >= 80 else ("OK", 0)
print(f"{state} five_hour={f5}% seven_day={d7}% resets_at={q['five_hour']['resets_at']}")
sys.exit(code)
