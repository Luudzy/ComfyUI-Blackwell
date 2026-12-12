#!/bin/bash
# Build one derived NVFP4 checkpoint, serve it with BALANCED flags and benchmark seeds sequentially (one GPU job at a time).
# Usage: variant_pipeline.sh <tag> <max_err> <margin|dyn> <amax.json> [seeds]   (tag becomes models/diffusion_models/v5_nvfp4_<tag>.safetensors)
set -u
cd /d/projetos/comfyui
tag=$1; maxerr=$2; margin=$3; amax=$4; seeds=${5:-399,401,402,403}
PY=.venv/Scripts/python.exe
SRC="F:/ComfyUI_windows_portable/ComfyUI/models/diffusion_models/One obsession_animaV5turbo.safetensors"
SENS=benchmarks/blackwell/results/sensitivity_v5turbo_mlp.json
DST=models/diffusion_models/v5_nvfp4_$tag.safetensors
R=.blackwell-runs
if [ ! -f $DST ]; then
  if [ "$margin" = dyn ]; then extra=""; else extra="--amax $amax --margin $margin"; fi
  $PY benchmarks/blackwell/make_nvfp4_v5.py "$SRC" $DST --sens $SENS --max-err $maxerr $extra > $R/make_$tag.log 2>&1 || { echo MAKE_FAILED; exit 1; }
fi
$PY - <<EOF
import json
w = json.load(open("$R/daily_v5.json"))
w["49"]["inputs"]["model_name"] = "v5_nvfp4_$tag.safetensors"
json.dump(w, open("$R/daily_$tag.json", "w"), indent=1)
EOF
$PY main.py --listen 127.0.0.1 --port 8190 --fast fp16_accumulation --use-ck-attention > $R/srv_$tag.log 2>&1 &
srv=$!
for i in $(seq 1 60); do curl -s localhost:8190/system_stats > /dev/null && break; sleep 2; done
mkdir -p $R/out_$tag
$PY benchmarks/blackwell/run_ws.py http://127.0.0.1:8190 $R/daily_$tag.json $seeds $R/out_$tag > $R/run_$tag.log 2>&1
kill $srv 2>/dev/null; sleep 3; taskkill //PID $srv //F > /dev/null 2>&1
echo DONE $tag
