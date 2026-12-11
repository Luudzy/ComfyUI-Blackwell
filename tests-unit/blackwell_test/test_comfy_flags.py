import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BW = os.path.join(ROOT, "benchmarks", "blackwell")
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}


def run(code):
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=ENV, capture_output=True, text=True, check=True).stdout.strip()


def test_argv_alone_is_ignored():
    # documents the trap: without enable_args_parsing the flag has no effect
    assert run("import sys; sys.argv=['x','--cpu']; from comfy.cli_args import args; print(args.cpu)") == "False"


def test_init_flags_applies_flags():
    code = f"import sys; sys.path.insert(0, r'{BW}'); from comfy_flags import init_flags; a = init_flags('--cpu', '--disable-dynamic-vram'); print(a.cpu, a.disable_dynamic_vram)"
    assert run(code) == "True True"


def test_init_flags_restores_argv():
    code = f"import sys; sys.path.insert(0, r'{BW}'); sys.argv=['keep','--mine']; from comfy_flags import init_flags; init_flags('--cpu'); print(sys.argv)"
    assert run(code) == "['keep', '--mine']"


def test_sweep_scripts_use_init_flags():
    for name, flag in (("layer_sensitivity_v2.py", "--disable-dynamic-vram"), ("make_daily_workflow.py", "--cpu")):
        src = open(os.path.join(BW, name), encoding="utf-8").read()
        assert f'init_flags("{flag}")' in src
        assert src.index("init_flags(") < src.index("import nodes") if "import nodes" in src else True
