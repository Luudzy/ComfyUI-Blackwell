# Installation (Windows)

Validated only on RTX 5060, Windows 11, Python 3.13, torch 2.12.1+cu130.

1. Clone the repository and create a venv: `python -m venv .venv`.
2. Install a CUDA 13 torch build, then `pip install -r requirements.txt`. `blackwell-pip-constraints.txt` (if present) pins versions known to work.
3. Run `powershell -ExecutionPolicy Bypass -File diagnose_blackwell.ps1` to check GPU, driver, torch, Kitchen and attention backends. It changes nothing.
4. Start with `blackwell_profile.bat BALANCED`.

No administrator rights, antivirus changes or CUDA Toolkit are required. Models stay where they are: use `extra_model_paths.yaml` (see `extra_model_paths.yaml.example`) to point at an existing models folder.
