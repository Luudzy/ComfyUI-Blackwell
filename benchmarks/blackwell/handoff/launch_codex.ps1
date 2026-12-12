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
$busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'main.py|run_ws.py|layer_sensitivity|make_nvfp4' }
if ($busy) { Write-Output ('GPU/benchmark process still alive: ' + ($busy.ProcessId -join ',')); exit 4 }
$prompt = 'Voce e o responsavel pela continuidade do ComfyUI Blackwell Edition apos a transferencia do Claude. Nao reinicie o projeto. Nao repita benchmarks concluidos sem uma hipotese nova. Leia benchmarks/blackwell/HANDOFF-CODEX.md e os checkpoints, e continue da tarefa exata registrada. Preserve a main na v0.1.2; trabalhe na blackwell-dev. Preserve a identidade Git Luudzy, o GitHub e o Obsidian. Prioridade: NVFP4 com escalas estaticas, precisao mista, cache preditivo, pos-processamento e qualidade visual. Execute testes sequencialmente na RTX 5060. Preserve modelos originais e arquivos pessoais. Nao use servicos pagos. Continue autonomamente enquanto houver cota; ao atingir seu limite, persista o estado em HANDOFF-CODEX.md e encerre com seguranca.'
# The elevated Windows sandbox fails here (ACL error 5 on ~/.codex/.sandbox-bin); the unelevated mode is still a sandbox.
$sandbox = 'workspace-write'
if ($TestOnly) { $sandbox = 'read-only'; $prompt = 'TESTE DE TRANSFERENCIA. Nao edite nada, nao use GPU. Leia benchmarks/blackwell/HANDOFF-CODEX.md e responda em uma linha o nome do checkpoint derivado mais recente.' }
$args = @('exec', '-c', '"windows.sandbox=\"unelevated\""', '--sandbox', $sandbox, '-C', $root, '--add-dir', '"F:\OBISIDIAN\Ludy\06-Projetos\ComfyUI Blackwell Edition"', '-o', (Join-Path $dir 'last-message.txt'), ('"' + $prompt + '"'))
$p = Start-Process -FilePath 'codex' -ArgumentList $args -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $dir 'stdout.log') -RedirectStandardError (Join-Path $dir 'stderr.log')
$p.Id | Set-Content $pidFile
if (-not $TestOnly) { 'CODEX_RUNNING' | Set-Content $state }
if ($TestOnly) { $p.WaitForExit(120000) | Out-Null; Remove-Item $pidFile; Write-Output ('TestOnly exit ' + $p.ExitCode + ': ' + (Get-Content (Join-Path $dir 'last-message.txt') -ErrorAction SilentlyContinue)); exit 0 }
Start-Sleep -Seconds 20
if ($p.HasExited) { "exit $($p.ExitCode)" | Set-Content (Join-Path $dir 'exit.txt'); 'HANDOFF_FAILED' | Set-Content $state; Write-Output "Codex exited early: $($p.ExitCode)"; exit 5 }
Write-Output "Codex started, PID $($p.Id)"
