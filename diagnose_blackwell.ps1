# Read-only diagnostics for ComfyUI Blackwell Edition. Changes nothing.
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { $py = 'python' }
Write-Host '--- nvidia-smi ---'
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
Write-Host '--- python / torch / backends ---'
& $py -c @"
import sys, torch
print('python', sys.version.split()[0])
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print('gpu', p.name, 'sm%d%d' % (p.major, p.minor), round(p.total_memory / 2**30, 2), 'GiB')
for m in ('comfy_kitchen', 'comfy_aimdo', 'triton', 'sageattention', 'sageattn3'):
    try:
        mod = __import__(m)
        print(m, getattr(mod, '__version__', 'ok'))
    except Exception as e:
        print(m, 'unavailable:', type(e).__name__)
"@
