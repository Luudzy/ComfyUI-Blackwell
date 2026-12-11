# Installer for ComfyUI Blackwell Edition. Creates .venv inside this repository only.
# It never touches other ComfyUI installs (including the Portable build) or system Python packages.
#   -CheckOnly   detect and report, install nothing
#   -Python      python executable to use (default: python on PATH)
#   -TorchIndex  PyTorch wheel index (default: CUDA 13.0)
param(
    [switch]$CheckOnly,
    [string]$Python = 'python',
    [string]$TorchIndex = 'https://download.pytorch.org/whl/cu130'
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$venv = Join-Path $root '.venv'
$warn = New-Object System.Collections.Generic.List[string]

Write-Host '--- GPU / driver ---'
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $smi) { throw 'nvidia-smi not found. An NVIDIA driver is required.' }
$gpu = (& nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader | Select-Object -First 1) -split ',\s*'
$cc = [double]($gpu[3] -replace ',', '.')
Write-Host ("GPU {0} | driver {1} | VRAM {2} | compute capability {3}" -f $gpu[0], $gpu[1], $gpu[2], $gpu[3])
if ($cc -lt 12.0) { $warn.Add("Compute capability $cc is not Blackwell consumer (SM120). This fork is only validated on SM120; NVFP4/Kitchen paths may be unavailable.") }
if ([version]$gpu[1] -lt [version]'580.0') { $warn.Add("Driver $($gpu[1]) is older than 580; CUDA 13 wheels need a recent driver.") }

Write-Host '--- Python ---'
$pyver = & $Python -c "import sys; print('%d.%d.%d' % sys.version_info[:3])"
Write-Host "python $pyver"
$pv = [version]$pyver
if ($pv.Major -ne 3 -or $pv.Minor -lt 10 -or $pv.Minor -gt 13) { throw "Python $pyver is not supported. Use 3.10 to 3.13 (validated: 3.13)." }

Write-Host '--- Existing environment ---'
if (Test-Path (Join-Path $venv 'Scripts\python.exe')) {
    & (Join-Path $venv 'Scripts\python.exe') -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda)" 2>$null
} else { Write-Host 'no .venv yet' }

$cons = Join-Path $root 'blackwell-pip-constraints.txt'
if (-not (Test-Path $cons)) { $warn.Add('blackwell-pip-constraints.txt missing: versions will not be pinned.') }
foreach ($w in $warn) { Write-Warning $w }
if ($CheckOnly) { Write-Host 'CheckOnly: nothing installed.'; return }

Write-Host '--- Install ---'
if (-not (Test-Path (Join-Path $venv 'Scripts\python.exe'))) { & $Python -m venv $venv; if ($LASTEXITCODE) { throw 'venv creation failed' } }
$vpy = Join-Path $venv 'Scripts\python.exe'
& $vpy -m pip install --upgrade pip
if ($LASTEXITCODE) { throw 'pip upgrade failed' }
$pipArgs = @('-m', 'pip', 'install', '--extra-index-url', $TorchIndex)
if (Test-Path $cons) { $pipArgs += @('-c', $cons) }
& $vpy @pipArgs torch torchvision
if ($LASTEXITCODE) { throw 'torch install failed' }
& $vpy @pipArgs -r (Join-Path $root 'requirements.txt')
if ($LASTEXITCODE) { throw 'requirements install failed' }
& $vpy -m pip check

Write-Host '--- Backends ---'
& $vpy -c "import torch; print('torch', torch.__version__, 'cuda available', torch.cuda.is_available())
import comfy_kitchen as ck; print('comfy_kitchen', getattr(ck,'__version__','ok'))"
Write-Host 'Done. Run diagnose_blackwell.ps1, then blackwell_profile.bat BALANCED.'
