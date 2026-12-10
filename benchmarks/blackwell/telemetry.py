"""Sample GPU device and Windows process memory metrics during a workflow."""

import ctypes as ct
from ctypes import wintypes
import json
import os
import platform
import shutil
import subprocess
from threading import Event, Lock, Thread
from time import perf_counter
import uuid

import psutil


class NvmlMemory(ct.Structure):
    _fields_ = [(name, ct.c_ulonglong) for name in ("total", "free", "used")]


class NvmlUtilization(ct.Structure):
    _fields_ = [("gpu", ct.c_uint), ("memory", ct.c_uint)]


class Nvml:
    def __init__(self, device_properties):
        self.lib = ct.WinDLL("nvml.dll")
        if self.lib.nvmlInit_v2():
            raise OSError("nvmlInit_v2 failed")
        self.handle = ct.c_void_p()
        try:
            gpu_uuid = str(device_properties.uuid)
            if not gpu_uuid.startswith("GPU-"):
                gpu_uuid = "GPU-" + gpu_uuid
            status = self.lib.nvmlDeviceGetHandleByUUID(gpu_uuid.encode("ascii"), ct.byref(self.handle))
            if status:
                raise OSError(f"NVML device lookup failed ({status})")
        except (AttributeError, OSError):
            self.close()
            raise

    def close(self):
        self.lib.nvmlShutdown()

    def read(self):
        power, tx, rx = ct.c_uint(), ct.c_uint(), ct.c_uint()
        memory, utilization = NvmlMemory(), NvmlUtilization()
        return {
            "board_power_w": (
                power.value / 1000 if self.lib.nvmlDeviceGetPowerUsage(self.handle, ct.byref(power)) == 0 else None
            ),
            "gpu_util_percent": (
                utilization.gpu if self.lib.nvmlDeviceGetUtilizationRates(self.handle, ct.byref(utilization)) == 0
                else None
            ),
            "device_fb_used_bytes": (
                memory.used if self.lib.nvmlDeviceGetMemoryInfo(self.handle, ct.byref(memory)) == 0 else None
            ),
            "pcie_tx_kb_per_s": (
                tx.value if self.lib.nvmlDeviceGetPcieThroughput(self.handle, 0, ct.byref(tx)) == 0 else None
            ),
            "pcie_rx_kb_per_s": (
                rx.value if self.lib.nvmlDeviceGetPcieThroughput(self.handle, 1, ct.byref(rx)) == 0 else None
            ),
        }


class VideoMemoryInfo(ct.Structure):
    _fields_ = [(name, ct.c_ulonglong) for name in ("budget", "usage", "available", "reservation")]


def com_call(pointer, index, result, argument_types, *args):
    vtable = ct.cast(pointer, ct.POINTER(ct.POINTER(ct.c_void_p))).contents
    method = ct.WINFUNCTYPE(result, ct.c_void_p, *argument_types)(vtable[index])
    return method(pointer, *args)


def release(pointer):
    com_call(pointer, 2, ct.c_ulong, ())


class Dxgi:
    def __init__(self, ordinal):
        # Match the exact WDDM adapter to CUDA's 8-byte LUID, including iGPU systems.
        cuda = ct.WinDLL("nvcuda.dll")
        luid = ct.create_string_buffer(8)
        node_mask = ct.c_uint()
        cuda_device = ct.c_int()
        if (cuda.cuInit(0) or cuda.cuDeviceGet(ct.byref(cuda_device), ordinal) or
                cuda.cuDeviceGetLuid(luid, ct.byref(node_mask), cuda_device)):
            raise OSError("CUDA adapter LUID unavailable")
        self.node = (node_mask.value & -node_mask.value).bit_length() - 1
        dxgi = ct.WinDLL("dxgi.dll")
        factory_id = uuid.UUID("7632e1f5-ee65-4dca-87fd-84cd75f8838d").bytes_le  # IDXGIFactory4
        adapter_id = uuid.UUID("645967a4-1392-4310-a798-8053ce3e93fd").bytes_le  # IDXGIAdapter3
        factory = ct.c_void_p()
        if dxgi.CreateDXGIFactory1(factory_id, ct.byref(factory)) != 0:
            raise OSError("IDXGIFactory4 unavailable")
        self.adapter = ct.c_void_p()
        try:
            # IDXGIFactory4::EnumAdapterByLuid passes LUID by value.
            if com_call(factory, 26, ct.c_long, (ct.c_int64, ct.c_void_p, ct.c_void_p),
                        int.from_bytes(luid.raw, "little", signed=True),
                        ct.cast(ct.c_char_p(adapter_id), ct.c_void_p), ct.byref(self.adapter)):
                raise OSError("IDXGIAdapter3 unavailable for CUDA LUID")
        finally:
            release(factory)

    def close(self):
        release(self.adapter)

    def read(self):
        readings = {}
        for segment, label in enumerate(("local", "nonlocal")):
            info = VideoMemoryInfo()
            # IDXGIAdapter3::QueryVideoMemoryInfo queries this process.
            status = com_call(self.adapter, 14, ct.c_long, (ct.c_uint, ct.c_uint, ct.c_void_p),
                              self.node, segment, ct.byref(info))
            readings[f"wddm_{label}_usage_bytes"] = info.usage if status == 0 else None
            readings[f"wddm_{label}_budget_bytes"] = info.budget if status == 0 else None
        return readings


class DeviceSampler:
    def __init__(self, properties, ordinal=0, interval=0.1):
        self.interval = interval
        self.process = psutil.Process()
        self.stop = Event()
        self.lock = Lock()
        self.samples = []
        self.available = {}
        self.providers = []
        for provider, args in ((Nvml, (properties,)), (Dxgi, (ordinal,))):
            try:
                self.providers.append(provider(*args))
                self.available[provider.__name__] = True
            except (AttributeError, OSError) as exc:
                self.available[provider.__name__] = str(exc)

    def __enter__(self):
        self.thread = Thread(target=self.collect, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        self.thread.join()
        for provider in self.providers:
            provider.close()

    def collect(self):
        while not self.stop.wait(self.interval):
            sample = self.read()
            with self.lock:
                self.samples.append(sample)

    def read(self):
        sample = {
            "time": perf_counter(),
            "rss_bytes": self.process.memory_info().rss,
            "system_ram_used_bytes": psutil.virtual_memory().used,
        }
        for provider in self.providers:
            sample.update(provider.read())
        return sample

    def between(self, start, end):
        with self.lock:
            return [sample for sample in self.samples if start <= sample["time"] <= end]


def summarize(samples, image_count):
    result = {"sample_count": len(samples)}
    keys = {key for sample in samples for key in sample} - {"time"}
    for key in sorted(keys):
        values = [sample[key] for sample in samples if sample.get(key) is not None]
        result[key] = {"peak": max(values), "mean": sum(values) / len(values)} if values else None

    # Board-wide sampled energy during covered intervals. No idle subtraction.
    # NVML board power can be device-averaged. PCIe samples are windows, not byte totals.
    intervals = [
        ((left["board_power_w"] + right["board_power_w"]) / 2, right["time"] - left["time"])
        for left, right in zip(samples, samples[1:])
        if left.get("board_power_w") is not None and right.get("board_power_w") is not None
    ]
    result["board_energy_j"] = sum(power * seconds for power, seconds in intervals) if intervals else None
    result["board_energy_sampled_seconds"] = sum(seconds for _, seconds in intervals)
    result["board_energy_j_per_image"] = result["board_energy_j"] / image_count if intervals else None
    return result


def command_line(command, timeout=12):
    try:
        return subprocess.check_output(
            command, text=True, encoding="utf-8", errors="replace", timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def environment():
    nvidia_query = (
        "name,driver_version,uuid,pci.bus_id,compute_cap,memory.total,driver_model.current,"
        "pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max"
    )
    powershell = shutil.which("pwsh") or shutil.which("powershell")
    host = command_line([powershell, "-NoProfile", "-Command",
                         "[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false); "
                         "@{os=(Get-CimInstance Win32_OperatingSystem | Select-Object Caption,BuildNumber); "
                         "cpu=(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors); "
                         "disks=@(Get-PhysicalDisk | Select-Object FriendlyName,MediaType,BusType,Size)} "
                         "| ConvertTo-Json -Compress -Depth 4"]) if powershell else None
    return {
        "host": json.loads(host) if host else None, "platform": platform.platform(),
        "pid": os.getpid(), "ram_bytes": psutil.virtual_memory().total,
        "gpu_driver_csv": command_line(["nvidia-smi", "--query-gpu=" + nvidia_query, "--format=csv"]),
        "nvcc": command_line(["nvcc", "--version"]), "nsys": command_line(["nsys", "--version"]),
    }
