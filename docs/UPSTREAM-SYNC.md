# Upstream sync

Remotes: `upstream` = Comfy-Org/ComfyUI, `origin` = this fork.

1. `git fetch upstream`; update local `master` fast-forward only.
2. Merge `master` into `upstream-sync`, resolve conflicts (the Blackwell diff touches few files: `comfy/ldm/cosmos/*`, `comfy_extras/nodes_upscale_model.py`).
3. Run the unit tests and the reference benchmark; compare against the last release.
4. Only then merge into `blackwell-dev`. Never merge blindly.

Known baseline: on upstream `master` 7569d1c57 in this environment, 45 unit tests already fail (seedvr2 internals, sensenova runtime, dynamic execution tests). They are unrelated to this fork.
