param([string]$Exe = "$PSScriptRoot/target/debug/blackwell-native.exe")
$ErrorActionPreference = "Stop"
$exePath = (Resolve-Path -LiteralPath $Exe).Path
$folder = Join-Path $PSScriptRoot ("target/bench-" + (Get-Date -Format yyyyMMdd-HHmmss))
New-Item -ItemType Directory -Path $folder -ErrorAction Stop | Out-Null
foreach ($count in 10,50,100,500,1000) {
    $log = "$folder/$count.log"
    $p = Start-Process -FilePath $exePath -ArgumentList '--port', '8191', '--bench', "$count" -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru
    $peak = 0
    $working = 0
    $cpu = 0
    $elapsed = [Diagnostics.Stopwatch]::StartNew()
    while (!$p.WaitForExit(15)) {
        if ($elapsed.Elapsed.TotalSeconds -gt 45) { throw "Timeout for PID $($p.Id)" }
        $p.Refresh()
        if ($p.HasExited) { break }
        $peak = [Math]::Max([int64]$peak, $p.PrivateMemorySize64)
        $working = [Math]::Max([int64]$working, $p.WorkingSet64)
        $cpu = $p.TotalProcessorTime.TotalMilliseconds
    }
    $p.WaitForExit()
    if ($p.ExitCode -ne 0) { throw (Get-Content -LiteralPath "$log.err" -Raw) }
    $metrics = (Get-Content -LiteralPath $log -Raw).Trim()
    if (!$metrics.StartsWith("nodes=$count ") -or $metrics.Contains("min_visible=0 ")) { throw "Missing frame metrics" }
    $row = [ordered]@{nodes=$count; privateBytes=$peak; workingSet=$working; cpuMs=$cpu; processMs=$elapsed.ElapsedMilliseconds; render=$metrics}
    $line = ConvertTo-Json -InputObject $row -Compress
    [IO.File]::AppendAllText("$folder/metrics.jsonl", $line + [Environment]::NewLine, [Text.UTF8Encoding]::new($false))
    Write-Output $line
}
Write-Output $folder
