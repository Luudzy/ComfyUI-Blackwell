"""Read Windows per-process dedicated memory without spawning a monitoring process."""
import ctypes as c
import os
import re
from ctypes import wintypes as w

import psutil

# The complete V5 path already reached 7.65 GiB on an 8 GiB card.
EXTERNAL_MIB = 768


class Counter(c.Structure):
    _fields_ = [("status", w.DWORD), ("number", c.c_int64)]


class Item(c.Structure):
    _fields_ = [("instance", w.LPWSTR), ("value", Counter)]


def external_usage(entries, owned):
    usage = {}
    for instance, value in entries:
        m = re.match(r"pid_(\d+)_", instance)
        if m and (pid := int(m[1])) not in owned and value > 0:
            usage[pid] = max(value, usage.get(pid, 0))
    return {pid: value >> 20 for pid, value in usage.items() if value >= EXTERNAL_MIB << 20}


class Guard:
    def __init__(self):
        self.query = w.HANDLE()
        self.counter = w.HANDLE()
        self.me = psutil.Process()
        if os.name != "nt":
            return
        self.pdh = c.WinDLL("pdh.dll")
        self.pdh.PdhOpenQueryW.argtypes = (w.LPCWSTR, c.c_size_t, c.POINTER(w.HANDLE))
        self.pdh.PdhAddEnglishCounterW.argtypes = (w.HANDLE, w.LPCWSTR, c.c_size_t, c.POINTER(w.HANDLE))
        self.pdh.PdhCollectQueryData.argtypes = (w.HANDLE,)
        self.pdh.PdhGetFormattedCounterArrayW.argtypes = (w.HANDLE, w.DWORD, c.POINTER(w.DWORD),
                                                          c.POINTER(w.DWORD), c.c_void_p)
        self.pdh.PdhCloseQuery.argtypes = (w.HANDLE,)
        if self.pdh.PdhOpenQueryW(None, 0, c.byref(self.query)):
            raise RuntimeError("GPU counter initialization failed")
        path = r"\GPU Process Memory(*)\Dedicated Usage"
        if self.pdh.PdhAddEnglishCounterW(self.query, path, 0, c.byref(self.counter)):
            self.close()
            raise RuntimeError("GPU memory counter missing")

    def read(self):
        if not self.query:
            return []
        if self.pdh.PdhCollectQueryData(self.query):
            raise RuntimeError("GPU memory counter unavailable")
        size, n = w.DWORD(), w.DWORD()
        for _ in range(4):
            buf = c.create_string_buffer(size.value) if size.value else None
            rc = self.pdh.PdhGetFormattedCounterArrayW(self.counter, 0x400, c.byref(size), c.byref(n), buf)
            if rc == 0 and buf is not None:
                items = c.cast(buf, c.POINTER(Item))
                return [(items[i].instance, items[i].value.number) for i in range(n.value)
                        if items[i].value.status in (0, 1)]
            if rc & 0xffffffff != 0x800007d2:  # PDH_MORE_DATA
                raise RuntimeError(f"GPU memory query failed {rc & 0xffffffff:#x}")
        raise RuntimeError("GPU process list is changing too quickly")

    def check(self):
        owned = {self.me.pid}
        owned.update(p.pid for p in self.me.children(recursive=True))
        other = external_usage(self.read(), owned)
        if other:
            raise RuntimeError(f"External GPU memory in use (PID: MiB) {other}. No other process will be stopped.")

    def close(self):
        if self.query:
            self.pdh.PdhCloseQuery(self.query)
            self.query = w.HANDLE()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


if __name__ == "__main__":
    with Guard() as guard:
        print("GPU process memory counters", len(guard.read()))
        try:
            guard.check()
        except RuntimeError as error:
            raise SystemExit(str(error)) from None
