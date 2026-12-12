"""Workspace ownership for the Claude/Codex handoff. One JSON file is the only source of truth; nothing here polls.

State file: .blackwell-runs/owner.json  {owner: claude|codex|validating, epoch, since, pid, create_time, exit_code}
  claude      Claude may work and use the GPU.
  codex       Codex owns the workspace. Claude must not run work, wait or poll; it stops its Goal loop (see hook-stop).
  validating  The Codex process ended; Claude owns only the read-only validation (validate) and then takes over.
GPU lock: .blackwell-runs/gpu.lock (O_EXCL, pid + create_time). A stale lock (dead pid) is removed automatically.

Commands: status | transfer PID | finished EXIT_CODE | validate | claim | hook-stop | gpu-acquire NAME | gpu-release
Exit codes of status: 0 claude, 10 codex alive, 11 codex recorded but process gone (needs finished/validate), 12 validating.
"""
import json
import os
import subprocess
import sys
import time

import psutil

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
RUNS = os.path.join(ROOT, ".blackwell-runs")
OWNER = os.path.join(RUNS, "owner.json")
GPU = os.path.join(RUNS, "gpu.lock")
HANDOFF = os.path.join(ROOT, "benchmarks", "blackwell", "HANDOFF-CODEX.md")


def read(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write(path, data):
    os.makedirs(RUNS, exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(data, f)
    os.replace(path + ".tmp", path)


def alive(pid, create_time):
    try:
        p = psutil.Process(pid)
        return p.is_running() and abs(p.create_time() - create_time) < 1 and p.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def state():
    s = read(OWNER) or {"owner": "claude", "epoch": 0}
    s["alive"] = s["owner"] == "codex" and alive(s.get("pid", -1), s.get("create_time", 0))
    return s


def set_owner(owner, **extra):
    old = read(OWNER) or {"epoch": 0}
    new = {"owner": owner, "epoch": old["epoch"] + 1, "since": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra}
    write(OWNER, new)
    return new


def gpu_busy():
    lock = read(GPU)
    if lock and alive(lock["pid"], lock["create_time"]):
        return lock
    if lock:
        os.remove(GPU)
    return None


def gpu_acquire(name):
    holder = gpu_busy()
    if holder:
        print(f"GPU busy: {holder['name']} pid {holder['pid']}")
        return 1
    me = psutil.Process(os.getppid())  # the calling shell/runner outlives this short command
    try:
        fd = os.open(GPU, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print("GPU busy")
        return 1
    with os.fdopen(fd, "w") as f:
        json.dump({"name": name, "pid": me.pid, "create_time": me.create_time()}, f)
    print(f"GPU acquired by {name} (pid {me.pid})")
    return 0


def validate():
    """Real completion check for a Codex run: process gone, no GPU lock, no benchmark server, a final message, a clean tracked tree
    (everything Codex changed is committed) and the handoff file updated after the transfer."""
    s = state()
    problems = []
    if s["alive"]:
        problems.append("Codex process is still running")
    if gpu_busy():
        problems.append("GPU lock is held")
    for p in psutil.process_iter(["pid", "cmdline"]):
        c = " ".join(p.info["cmdline"] or [])
        if any(k in c for k in ("run_ws.py", "layer_sensitivity", "make_nvfp4")) or ("main.py" in c and "--port" in c and ".venv" in c.lower()):
            problems.append(f"benchmark process {p.info['pid']}")
    last = os.path.join(RUNS, "codex_handoff", "last-message.txt")
    if not os.path.exists(last) or os.path.getmtime(last) < os.path.getmtime(OWNER):
        problems.append("no final Codex message after the transfer")
    if os.path.getmtime(HANDOFF) < os.path.getmtime(OWNER):
        problems.append("HANDOFF-CODEX.md was not updated by Codex")
    dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    if dirty:
        problems.append("uncommitted tracked edits: " + dirty.replace("\n", "; "))
    return problems


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "status"
    s = state()
    if cmd == "status":
        print(json.dumps({k: s[k] for k in s if k != "create_time"}))
        return {"claude": 0, "codex": 10 if s["alive"] else 11, "validating": 12}[s["owner"]]
    if cmd == "transfer":
        pid = int(argv[2])
        set_owner("codex", pid=pid, create_time=psutil.Process(pid).create_time())
        return 0
    if cmd == "finished":
        set_owner("validating", exit_code=int(argv[2]))
        return 0
    if cmd == "validate":
        problems = validate()
        if problems:
            print("NOT VALIDATED: " + " | ".join(problems))
            return 1
        print("VALIDATED: Codex finished cleanly")
        return 0
    if cmd == "claim":
        if s["alive"]:
            print("refused: Codex is running")
            return 1
        set_owner("claude")
        return 0
    if cmd == "gpu-acquire":
        return gpu_acquire(argv[2])
    if cmd == "gpu-release":
        lock = read(GPU)
        if lock and lock["pid"] == os.getppid():
            os.remove(GPU)
        return 0
    if cmd == "hook-stop":
        # Claude Code Stop / UserPromptSubmit hook. While Codex owns the workspace, end Claude's turn and Goal loop with no further output.
        if s["alive"]:
            print(json.dumps({"continue": False, "stopReason": f"Codex owns the workspace (epoch {s['epoch']}). Claude is idle until owner.json changes."}))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
