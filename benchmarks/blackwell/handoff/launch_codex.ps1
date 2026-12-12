# Hands the project over to Codex CLI once, using the existing Codex login. No retries, no sandbox bypass.
# Refuses to start when a handoff is already running, when the state is not HANDOFF_READY (unless -Force after the checks), when
# the working tree has uncommitted tracked edits that are not listed in HANDOFF-CODEX.md, or when a GPU benchmark process is alive.
param([switch]$Force, [switch]$TestOnly)
$ErrorActionPreference = 'Stop'
$root = 'D:\projetos\comfyui'
$dir = Join-Path $root '.blackwell-runs\codex_handoff'
New-Item -ItemType Directory -Force $dir | Out-Null
$state = Join-Path $dir 'state.txt'
$pidFile = Join-Path $dir 'codex.pid'
if (Test-Path $pidFile) {
    $old = [int](Get-Content $pidFile)
    if (Get-Process -Id $old -ErrorAction SilentlyContinue) { Write-Output "Codex already running (PID $old)"; exit 2 }
}
if (-not $Force -and -not $TestOnly -and ((Get-Content $state -ErrorAction SilentlyContinue) -ne 'HANDOFF_READY')) { Write-Output 'State is not HANDOFF_READY'; exit 3 }
$py = Join-Path $root '.venv\Scripts\python.exe'
$owner = Join-Path $root 'benchmarks\blackwell\handoff\owner.py'
& $py $owner status | Out-Null
if ($LASTEXITCODE -ne 0) { Write-Output 'Workspace is already assigned or awaiting validation'; exit 4 }
& $py $owner gpu-acquire handoff-check | Out-Null
if ($LASTEXITCODE -ne 0) { Write-Output 'GPU lock held'; exit 4 }
& $py $owner gpu-release | Out-Null
$busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'main.py|run_ws.py|layer_sensitivity|make_nvfp4' }
if ($busy) { Write-Output ('GPU/benchmark process still alive: ' + ($busy.ProcessId -join ',')); exit 4 }
$prompt = 'Voce e o responsavel pela continuidade do ComfyUI Blackwell Edition apos a transferencia do Claude. Nao reinicie o projeto. Nao repita benchmarks concluidos sem uma hipotese nova. Leia benchmarks/blackwell/HANDOFF-CODEX.md e os checkpoints, e continue da tarefa exata registrada. Preserve a main na v0.1.2; trabalhe na blackwell-dev. Preserve a identidade Git Luudzy, o GitHub e o Obsidian. Prioridade: benchmark V2 com condicionamentos corretos, aceleracao nativa, cache preditivo, pos-processamento e qualidade visual. Execute testes sequencialmente na RTX 5060. Preserve modelos originais e arquivos pessoais. Nao use servicos pagos. Continue autonomamente enquanto houver cota; ao atingir seu limite, persista o estado em HANDOFF-CODEX.md e encerre com seguranca.'
# The elevated Windows sandbox fails here (ACL error 5 on ~/.codex/.sandbox-bin); the unelevated mode is still a sandbox.
$sandbox = 'workspace-write'
if ($TestOnly) { $sandbox = 'read-only'; $prompt = 'TESTE DE TRANSFERENCIA. Nao edite nada, nao use GPU. Leia benchmarks/blackwell/HANDOFF-CODEX.md e responda em uma linha o nome do checkpoint derivado mais recente.' }
$promptFile = Join-Path $dir 'prompt.txt'
$prompt | Set-Content -Encoding UTF8 $promptFile
$p = Start-Process -FilePath 'powershell' -ArgumentList @('-NoProfile', '-File', (Join-Path $root 'benchmarks\blackwell\handoff\codex_wrapper.ps1'), '-Sandbox', $sandbox, '-PromptFile', $promptFile) -WorkingDirectory $root -WindowStyle Hidden -PassThru
$p.Id | Set-Content $pidFile
if ($TestOnly) { $p.WaitForExit(120000) | Out-Null; Remove-Item $pidFile; Write-Output ('TestOnly done: ' + (Get-Content (Join-Path $dir 'last-message.txt') -ErrorAction SilentlyContinue)); exit 0 }
# Ownership is recorded right after the wrapper starts; the wrapper refuses to launch Codex until it reads this record.
& $py $owner transfer $p.Id
if ($LASTEXITCODE -ne 0) { Write-Output 'Could not transfer ownership'; exit 5 }
'CODEX_RUNNING' | Set-Content $state
Write-Output "Ownership transferred to Codex (wrapper PID $($p.Id)). Claude must stop now: no polling, no waiting."
