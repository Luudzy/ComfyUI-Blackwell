# Runs Codex once in the foreground of a hidden wrapper process and records the real exit in owner.json (no polling anywhere).
param([string]$Sandbox, [string]$PromptFile)
$root = 'D:\projetos\comfyui'
$dir = Join-Path $root '.blackwell-runs\codex_handoff'
$py = Join-Path $root '.venv\Scripts\python.exe'
$owner = Join-Path $root 'benchmarks\blackwell\handoff\owner.py'
$prompt = Get-Content -Raw $PromptFile
& codex exec -c 'windows.sandbox="unelevated"' --sandbox $Sandbox -C $root --add-dir 'F:\OBISIDIAN\Ludy\06-Projetos\ComfyUI Blackwell Edition' -o (Join-Path $dir 'last-message.txt') $prompt 1> (Join-Path $dir 'stdout.log') 2> (Join-Path $dir 'stderr.log')
$code = $LASTEXITCODE
if ($Sandbox -ne 'read-only') { & $py $owner finished $code }
if ($Sandbox -ne 'read-only') { $(if ($code -eq 0) { 'CODEX_FINISHED' } else { 'HANDOFF_FAILED' }) | Set-Content (Join-Path $dir 'state.txt') }
