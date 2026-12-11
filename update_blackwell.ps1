# Update helper for ComfyUI Blackwell Edition. Read-only unless -Apply is given.
#   (default)        fetch origin (this fork) and upstream (original ComfyUI), report; changes no files
#   -Apply           fast-forward the current branch to origin/<branch>; never merges upstream, never discards work
#   -Stash           with -Apply: stash local changes (including untracked) first and restore them afterwards
#   -FixRemotes      add the missing 'origin' or 'upstream' remote with the expected URL
param([switch]$Apply, [switch]$Stash, [switch]$FixRemotes)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$expected = @{ origin = 'https://github.com/Luudzy/ComfyUI-Blackwell.git'; upstream = 'https://github.com/Comfy-Org/ComfyUI.git' }

function GitRun { & git.exe @args; if ($LASTEXITCODE) { throw "git $($args -join ' ') failed" } }
function GitOut { (& git.exe @args 2>$null) }

$branch = (GitOut rev-parse --abbrev-ref HEAD)
Write-Host "Branch: $branch"
$remotes = @(GitOut remote)
foreach ($name in $expected.Keys) {
    if ($remotes -notcontains $name) {
        if ($FixRemotes) { GitRun remote add $name $expected[$name]; Write-Host "Added remote $name" }
        else { Write-Warning "Remote '$name' is missing (expected $($expected[$name])). Run with -FixRemotes."; continue }
    }
    $url = (GitOut remote get-url $name)
    if ($url -ne $expected[$name]) { Write-Warning "Remote '$name' points to $url, expected $($expected[$name])." }
}
$remotes = @(GitOut remote)

$dirty = @(GitOut status --porcelain)
if ($dirty.Count) { Write-Host "Local changes: $($dirty.Count) file(s) (kept; -Apply refuses unless -Stash)" }

if ($remotes -contains 'origin') {
    GitRun fetch origin --tags --prune
    $head = (GitOut rev-parse HEAD)
    if (GitOut rev-parse --verify --quiet "origin/$branch") {
        $behind = [int](GitOut rev-list --count "HEAD..origin/$branch")
        $ahead = [int](GitOut rev-list --count "origin/$branch..HEAD")
        Write-Host "Blackwell Edition ($branch): $behind new commit(s) on origin, $ahead local commit(s) not pushed"
    } else { Write-Host "origin has no branch '$branch'" }
    $latest = (GitOut tag -l 'blackwell-v*' --sort=-v:refname | Select-Object -First 1)
    $current = (GitOut describe --tags --abbrev=0 --match 'blackwell-v*')
    Write-Host "Latest release tag: $latest (this checkout is based on: $current)"
}
if ($remotes -contains 'upstream') {
    GitRun fetch upstream master
    $n = [int](GitOut rev-list --count 'HEAD..upstream/master')
    Write-Host "Original ComfyUI: $n commit(s) on upstream/master not in this checkout. Informational only; see docs/UPSTREAM-SYNC.md before merging."
}

if (-not $Apply) { Write-Host 'Report only. Use -Apply to fast-forward from origin.'; return }
if ($remotes -notcontains 'origin' -or -not (GitOut rev-parse --verify --quiet "origin/$branch")) { throw "No origin/$branch to update from." }
if ($dirty.Count -and -not $Stash) { throw 'Local changes present. Commit them, or re-run with -Stash.' }
if ($dirty.Count) { GitRun stash push -u -m "blackwell-update $(Get-Date -Format s)" }
try { GitRun merge --ff-only "origin/$branch" }
catch { Write-Warning 'Fast-forward not possible (local branch diverged). Nothing was changed. To undo a stash use: git stash pop'; throw }
finally { if ($dirty.Count) { & git.exe stash pop; if ($LASTEXITCODE) { Write-Warning 'Stash pop had conflicts; your changes are still in git stash list.' } } }
Write-Host 'Updated. Re-run install_blackwell.ps1 if requirements.txt or blackwell-pip-constraints.txt changed.'
