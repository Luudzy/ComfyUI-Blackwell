# Safe update: fetches upstream master only, then shows what is new. Does not merge.
git fetch upstream master
git status -sb
git log --oneline HEAD..upstream/master -n 20
Write-Host 'Review docs/UPSTREAM-SYNC.md before merging.'
