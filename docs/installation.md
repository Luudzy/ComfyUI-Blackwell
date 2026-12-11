# Installation (Windows)

Installer validated in a throwaway clone (Python 3.12, fresh venv: pip check clean, CUDA available, Kitchen imports). Environment validated only on RTX 5060, Windows 11, Python 3.13, torch 2.12.1+cu130.

1. Clone the repository.
2. Run `powershell -ExecutionPolicy Bypass -File install_blackwell.ps1` (add `-CheckOnly` to only detect GPU, driver, VRAM, compute capability and Python; `-Python <exe>` to pick an interpreter, 3.10 to 3.13). It creates `.venv` inside the repo, installs CUDA 13 torch and `requirements.txt` under `blackwell-pip-constraints.txt`, runs `pip check` and imports Comfy Kitchen. It touches no other install.
3. Run `powershell -ExecutionPolicy Bypass -File diagnose_blackwell.ps1` to check GPU, driver, torch, Kitchen and attention backends. It changes nothing.
4. Start with `blackwell_profile.bat BALANCED`.

No administrator rights, antivirus changes or CUDA Toolkit are required. Models stay where they are: use `extra_model_paths.yaml` (see `extra_model_paths.yaml.example`) to point at an existing models folder.

## Updating
`powershell -ExecutionPolicy Bypass -File update_blackwell.ps1` reports new commits on `origin` (this fork), the latest `blackwell-v*` release tag, and how far the original ComfyUI (`upstream`) has moved. It changes nothing. `-Apply` fast-forwards to `origin/<branch>` and refuses if you have local changes unless you add `-Stash`, which restores them afterwards. `-FixRemotes` adds a missing `origin` or `upstream`. Upstream is never merged automatically (see docs/UPSTREAM-SYNC.md).

## Recovery
If an update goes wrong: `git reflog` shows the previous commit, `git reset --hard <that commit>` returns to it (commit or stash local work first), then re-run `install_blackwell.ps1`. To return to a release: `git checkout blackwell-v0.1.1`.
