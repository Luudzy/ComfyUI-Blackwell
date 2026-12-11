# Installation (Windows)

Installer validated in a throwaway clone (Python 3.12, fresh venv: pip check clean, CUDA available, Kitchen imports). Environment validated only on RTX 5060, Windows 11, Python 3.13, torch 2.12.1+cu130.

1. Clone the repository.
2. Run `powershell -ExecutionPolicy Bypass -File install_blackwell.ps1` (add `-CheckOnly` to only detect GPU, driver, VRAM, compute capability and Python; `-Python <exe>` to pick an interpreter, 3.10 to 3.13). It creates `.venv` inside the repo, installs CUDA 13 torch and `requirements.txt` under `blackwell-pip-constraints.txt`, runs `pip check` and imports Comfy Kitchen. It touches no other install.
3. Run `powershell -ExecutionPolicy Bypass -File diagnose_blackwell.ps1` to check GPU, driver, torch, Kitchen and attention backends. It changes nothing.
4. Start with `blackwell_profile.bat BALANCED`.

No administrator rights, antivirus changes or CUDA Toolkit are required. Models stay where they are: use `extra_model_paths.yaml` (see `extra_model_paths.yaml.example`) to point at an existing models folder.
