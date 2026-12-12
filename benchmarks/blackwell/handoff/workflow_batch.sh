#!/bin/bash
# Run several API workflows (name without daily_ prefix and .json) on one BALANCED server, seeds sequential, images to .blackwell-runs/out_<name>.
# Usage: workflow_batch.sh <seeds> <name> [<name> ...]
cd /d/projetos/comfyui
seeds=$1; shift
PY=.venv/Scripts/python.exe; R=.blackwell-runs
$PY main.py --listen 127.0.0.1 --port 8190 --fast fp16_accumulation --use-ck-attention > $R/srv_batch.log 2>&1 &
srv=$!
for i in $(seq 1 60); do curl -s localhost:8190/system_stats > /dev/null && break; sleep 2; done
for n in "$@"; do
  mkdir -p $R/out_$n
  $PY benchmarks/blackwell/run_ws.py http://127.0.0.1:8190 $R/daily_$n.json $seeds $R/out_$n > $R/run_$n.log 2>&1
done
kill $srv 2>/dev/null; sleep 3; taskkill //PID $srv //F > /dev/null 2>&1
echo DONE
