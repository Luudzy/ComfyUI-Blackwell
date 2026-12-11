# Safe update: fetches only, then shows what is new. Does not merge.
git fetch --all --prune
git status -sb
git log --oneline HEAD..upstream/master -n 20
Write-Host 'Review docs/UPSTREAM-SYNC.md before merging.'
