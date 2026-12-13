param(
    [int]$Port, [string]$Scratch, [string]$Backend, [string]$Native,
    [string]$Brave = "$env:ProgramFiles/BraveSoftware/Brave-Browser/Application/brave.exe"
)
$ErrorActionPreference = 'Stop'
$env:BLACKWELL_IDLE_SAMPLE = '1'
$endpoint = "http://127.0.0.1:$Port/"
$env:WEBVIEW2_USER_DATA_FOLDER = Join-Path $Scratch 'webview'
$default = Join-Path $Backend 'default_workflow.json'
if (!(Test-Path -LiteralPath $default)) { throw 'Expected local default workflow' }
$graph = Invoke-RestMethod ($endpoint+'default_workflow')
if ($graph.nodes.Count -ne (Get-Content -Raw $default | ConvertFrom-Json).nodes.Count) { throw 'Default graph mismatch' }
$apps = @(
    @{name='native';exe=$Native;params=@('--port',"$Port",'--workflow',('"{0}"' -f $default))},
    @{name='webview';exe=(Join-Path (Split-Path $Native) 'blackwell-compat.exe');params=@('--port',"$Port")},
    @{name='brave';exe=$Brave;params=@(('--user-data-dir="{0}/brave"' -f $Scratch),'--start-minimized','--no-first-run','--no-default-browser-check','--window-size=1370,840',("--app=$endpoint"))}
)
function Get-TreeStats([int]$RootId) {
    $all = Get-CimInstance Win32_Process -Property ProcessId,ParentProcessId
    $ids = [Collections.Generic.HashSet[int]]::new()
    [void]$ids.Add($RootId)
    do {
        $old = $ids.Count
        foreach($proc in $all) {if ($ids.Contains($proc.ParentProcessId)) {[void]$ids.Add($proc.ProcessId)}}
    } while($ids.Count -gt $old)
    $ps = @(Get-Process -Id @($ids) -ErrorAction SilentlyContinue)
    $private = @(Get-CimInstance Win32_PerfFormattedData_PerfProc_Process -ErrorAction SilentlyContinue | Where-Object {$ids.Contains($_.IDProcess)})
    $gpumem = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory -ErrorAction SilentlyContinue | Where-Object {$_.Name -match '^pid_(\d+)_' -and $ids.Contains([int]$Matches[1])})
    $engines = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine -ErrorAction SilentlyContinue | Where-Object {$_.Name -match '^pid_(\d+)_' -and $ids.Contains([int]$Matches[1])})
    [ordered]@{
        processes=$ps.Count
        privateBytes=($ps.PrivateMemorySize64 | Measure-Object -Sum).Sum
        workingSet=($ps.WorkingSet64 | Measure-Object -Sum).Sum
        privateWorkingSet=($private.WorkingSetPrivate | Measure-Object -Sum).Sum
        cpuSeconds=($ps.CPU | Measure-Object -Sum).Sum
        time=[Diagnostics.Stopwatch]::GetTimestamp()
        dedicatedBytes=($gpumem.DedicatedUsage | Measure-Object -Sum).Sum
        sharedBytes=($gpumem.SharedUsage | Measure-Object -Sum).Sum
        busiestEngine=($engines.UtilizationPercentage | Measure-Object -Maximum).Maximum
        gpuRecords=$gpumem.Count
    }
}
foreach($app in $apps){
    $name=$app.name
    if (!(Test-Path -LiteralPath $app.exe)) {throw "Missing $name"}
    $own=Start-Process -FilePath $app.exe -ArgumentList $app.params -WorkingDirectory $Scratch -WindowStyle Hidden -RedirectStandardOutput "$Scratch/$name.out" -RedirectStandardError "$Scratch/$name.err" -PassThru
    try{
        Start-Sleep -Seconds 12
        if ($own.HasExited) {throw ("$name exited early " + (Get-Content "$Scratch/$name.err" -Tail 4))}
        $first=Get-TreeStats $own.Id
        Start-Sleep -Seconds 8
        if ($own.HasExited) {throw "$name ended before the idle sample"}
        $last=Get-TreeStats $own.Id
        if ($own.HasExited -or !$first.processes -or !$last.processes -or $last.cpuSeconds -lt $first.cpuSeconds) {throw "Invalid process sample for $name"}
        if($name -eq 'webview' -and !(Select-String -LiteralPath "$Scratch/$name.out" -Pattern 'local_document=finished' -Quiet)){throw 'WebView2 did not load the local document'}
        $span=($last.time-$first.time)/[Diagnostics.Stopwatch]::Frequency
        [ordered]@{
            app=$name
            defaultNodes=$graph.nodes.Count
            first=$first
            last=$last
            seconds=$span
            cpuOneCorePct=100*($last.cpuSeconds-$first.cpuSeconds)/$span
        } | ConvertTo-Json -Depth 4 -Compress
    }finally{
        if(!$own.HasExited){
            [void]$own.CloseMainWindow()
            if(!$own.WaitForExit(4000)){$own.Kill($true);$own.WaitForExit()}
        }
    }
    Start-Sleep -Seconds 2
    if($name -eq 'webview'){Get-Content "$Scratch/$name.out" -Tail 2}
}
