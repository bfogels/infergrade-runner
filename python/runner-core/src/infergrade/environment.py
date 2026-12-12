"""Environment and hardware detection for InferGrade runner executions."""

import json
import os
import platform
import re
import subprocess
from typing import Any, Dict, Optional

from infergrade.utils import stable_hash


_PHYSICAL_MEMORY_RE = re.compile(r"([0-9.]+)\s*GB", re.IGNORECASE)


def _run_command(command) -> Optional[str]:
    """Run a shell command and return stripped stdout when it succeeds."""
    # Minimal macOS launch environments can omit /usr/sbin from both probes' PATH.
    if command[0] in ("sysctl", "system_profiler") and platform.system().lower() == "darwin":
        command = ["/usr/sbin/" + command[0], *command[1:]]
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    output = (completed.stdout or "").strip()
    return output or None


def _parse_gb(raw_value: str) -> Optional[float]:
    """Parse a memory string like `16 GB` into a float."""
    if not raw_value:
        return None
    match = _PHYSICAL_MEMORY_RE.search(str(raw_value))
    if not match:
        return None
    return round(float(match.group(1)), 2)


def _numeric_memory_gb(raw_value: Any) -> Optional[float]:
    """Coerce a raw memory quantity in bytes or MiB-like units into GiB."""
    if raw_value in (None, ""):
        return None
    try:
        numeric = float(str(raw_value).replace(",", "").strip())
    except ValueError:
        return None
    if numeric <= 0:
        return None
    if numeric > 1024 ** 3:
        return round(numeric / float(1024 ** 3), 2)
    if numeric > 1024:
        return round(numeric / 1024.0, 2)
    return round(numeric, 2)


def _detect_memory_gb() -> Optional[float]:
    """Detect total system memory across common Linux and macOS environments."""
    sysctl_mem = _run_command(["sysctl", "-n", "hw.memsize"])
    if sysctl_mem:
        try:
            return round(int(sysctl_mem) / float(1024 ** 3), 2)
        except ValueError:
            pass
    if os.path.exists("/proc/meminfo"):
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("MemTotal:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            return round(int(parts[1]) / float(1024 ** 2), 2)
        except Exception:
            pass
    if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        return round((page_size * phys_pages) / float(1024 ** 3), 2)
    return None


def _detect_nvidia_gpu() -> Optional[Dict[str, Any]]:
    """Detect NVIDIA accelerators through `nvidia-smi` when available."""
    output = _run_command(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if not output:
        return None
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines:
        return None
    models = []
    vrams = []
    driver_versions = []
    devices = []
    for line in lines:
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        models.append(parts[0])
        try:
            memory_mib = float(parts[1])
            vrams.append(memory_mib)
            devices.append({"model": parts[0], "vram_gb": round(memory_mib / 1024.0, 2)})
        except ValueError:
            continue
        if len(parts) >= 3 and parts[2]:
            driver_versions.append(parts[2])
    cuda_output = _run_command(["nvidia-smi"])
    cuda_version = None
    if cuda_output:
        match = re.search(r"CUDA Version:\s*([0-9.]+)", cuda_output)
        if match:
            cuda_version = match.group(1)
    if not models:
        return None
    return {
        "accelerator_type": "gpu",
        "accelerator_vendor": "nvidia",
        "accelerator_model": models[0],
        "accelerator_vram_gb": round(max(vrams) / 1024.0, 2) if vrams else None,
        "accelerator_count": len(models),
        "accelerator_devices": devices,
        "accelerator_vram_total_gb": round(sum(vrams) / 1024.0, 2) if len(vrams) == len(models) else None,
        "hardware_class": "nvidia_gpu",
        "memory_architecture": "discrete_vram",
        "accelerator_api": "cuda",
        "driver_versions": {
            "nvidia": driver_versions[0] if driver_versions else None,
            "cuda": cuda_version,
        },
    }


def _find_first_matching_value(payload: Dict[str, Any], candidates) -> Optional[Any]:
    """Find the first value whose key loosely matches one of the candidate substrings."""
    for key, value in payload.items():
        lowered = str(key).lower()
        if any(candidate in lowered for candidate in candidates) and value not in (None, ""):
            return value
    return None


def _detect_amd_gpu() -> Optional[Dict[str, Any]]:
    """Detect AMD/ROCm accelerators through `rocm-smi` when available."""
    output = _run_command(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"])
    if not output:
        return None
    try:
        payload = json.loads(output)
    except json.JSONDecodeError:
        return _detect_apple_silicon_fallback()
    if not isinstance(payload, dict):
        return None
    cards = [value for value in payload.values() if isinstance(value, dict)]
    if not cards:
        return None
    models = []
    vrams = []
    for card in cards:
        model = _find_first_matching_value(card, ["card sku", "card model", "product name", "device name", "series"])
        if model:
            models.append(str(model))
        vram_value = _find_first_matching_value(card, ["vram total memory", "total memory"])
        vram_gb = _numeric_memory_gb(vram_value)
        if vram_gb is not None:
            vrams.append(vram_gb)
    if not models:
        return None
    return {
        "accelerator_type": "gpu",
        "accelerator_vendor": "amd",
        "accelerator_model": models[0],
        "accelerator_vram_gb": max(vrams) if vrams else None,
        "accelerator_count": len(models),
        "hardware_class": "amd_gpu",
        "memory_architecture": "discrete_vram",
        "accelerator_api": "rocm",
    }


_INTEL_DISCRETE_DEVICE_RANGES = ((0x5690, 0x56FF), (0xE200, 0xE2FF))  # Arc Alchemist, Battlemage


def _classify_pci_gpu(vendor: int, device: int, pci_class: int) -> Optional[str]:
    """Mirror the Runner engine: AMD GPUs and discrete Intel Arc use Vulkan."""
    if pci_class >> 16 != 0x03:
        return None
    if vendor == 0x1002:
        return "amd"
    if vendor == 0x8086 and any(low <= device <= high for low, high in _INTEL_DISCRETE_DEVICE_RANGES):
        return "intel"
    return None


def _read_sysfs_hex(path: str) -> Optional[int]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return int(handle.read().strip(), 16)
    except (OSError, ValueError):
        return None


def _vulkan_gpu_payload(vendor: str, models, vrams, count: Optional[int] = None) -> Dict[str, Any]:
    label = "AMD GPU" if vendor == "amd" else "Intel Arc GPU"
    return {
        "accelerator_type": "gpu",
        "accelerator_vendor": vendor,
        "accelerator_model": models[0] if models else label,
        "accelerator_vram_gb": max(vrams) if vrams else None,
        "accelerator_count": max(1, count or len(models)),
        "hardware_class": "amd_gpu" if vendor == "amd" else "intel_gpu",
        # AMD PCI/name discovery also includes integrated APUs. A reported
        # VRAM pool can be firmware-reserved UMA; it does not prove dedicated VRAM.
        "memory_architecture": "unknown" if vendor == "amd" else "discrete_vram",
        "accelerator_api": "vulkan",
    }


def _detect_vulkan_gpu(drm_root: str = "/sys/class/drm") -> Optional[Dict[str, Any]]:
    """Detect AMD or Intel Arc GPUs that the managed Vulkan build drives.

    Runs after NVIDIA and ROCm detection, so it covers AMD hosts without ROCm
    tooling and Intel Arc. Integrated Intel graphics stay CPU-only.
    """
    system = platform.system().lower()
    if system == "linux":
        try:
            cards = sorted(name for name in os.listdir(drm_root) if name.startswith("card") and "-" not in name)
        except OSError:
            return None
        found: Dict[str, Dict[str, list]] = {}
        for card in cards:
            device_dir = os.path.join(drm_root, card, "device")
            vendor_id = _read_sysfs_hex(os.path.join(device_dir, "vendor"))
            device_id = _read_sysfs_hex(os.path.join(device_dir, "device"))
            pci_class = _read_sysfs_hex(os.path.join(device_dir, "class"))
            if vendor_id is None or device_id is None or pci_class is None:
                continue
            vendor = _classify_pci_gpu(vendor_id, device_id, pci_class)
            if not vendor:
                continue
            bucket = found.setdefault(vendor, {"models": [], "vrams": [], "count": 0})
            bucket["count"] += 1
            try:
                with open(os.path.join(device_dir, "product_name"), "r", encoding="utf-8") as handle:
                    name = handle.read().strip()
                if name:
                    bucket["models"].append(name)
            except OSError:
                pass
            vram_bytes = _read_sysfs_hex_or_int(os.path.join(device_dir, "mem_info_vram_total"))
            if vram_bytes:
                bucket["vrams"].append(round(vram_bytes / (1024.0 ** 3), 2))
        for vendor in ("amd", "intel"):
            if vendor in found:
                return _vulkan_gpu_payload(vendor, found[vendor]["models"], found[vendor]["vrams"], found[vendor]["count"])
        return None
    if system == "windows":
        output = _run_command(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                               "(Get-CimInstance Win32_VideoController).Name"])
        if not output:
            return None
        names = [line.strip() for line in output.splitlines() if line.strip()]
        amd = [name for name in names if "radeon" in name.lower() or name.lower().startswith("amd ")]
        if amd:
            return _vulkan_gpu_payload("amd", amd, [])
        arc = [name for name in names if "intel" in name.lower() and "arc" in name.lower()]
        if arc:
            return _vulkan_gpu_payload("intel", arc, [])
    return None


def _read_sysfs_hex_or_int(path: str) -> Optional[int]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = handle.read().strip()
        return int(raw, 16) if raw.lower().startswith("0x") else int(raw)
    except (OSError, ValueError):
        return None


def _detect_apple_silicon_gpu() -> Optional[Dict[str, Any]]:
    """Detect Apple Silicon GPU characteristics through `system_profiler`."""
    if platform.system().lower() != "darwin":
        return None
    output = _run_command(["system_profiler", "SPDisplaysDataType", "SPHardwareDataType", "-json"])
    if not output:
        return _detect_apple_silicon_fallback()
    try:
        payload = json.loads(output)
    except json.JSONDecodeError:
        return None
    displays = payload.get("SPDisplaysDataType") or []
    hardware = (payload.get("SPHardwareDataType") or [{}])[0]
    if not displays:
        return _detect_apple_silicon_fallback(hardware)
    # Intel Macs also report displays. Require a host signal before treating
    # system RAM as unified GPU memory, including under Rosetta.
    chip = str(hardware.get("chip_type") or "").strip()
    if not re.match(r"Apple [AM]\d+\b", chip, re.IGNORECASE) and _detect_cpu_architecture() not in ("arm64", "aarch64"):
        return None
    gpu = displays[0]
    model = gpu.get("sppci_model") or gpu.get("_name") or hardware.get("chip_type")
    vendor = gpu.get("spdisplays_vendor") or "apple"
    memory_gb = _parse_gb(str(hardware.get("physical_memory") or "")) or _detect_memory_gb()
    accelerator_type = "unified_memory_gpu"
    device_type = str(gpu.get("sppci_device_type") or "").lower()
    if "gpu" in device_type:
        accelerator_type = "gpu"
    return {
        "accelerator_type": accelerator_type,
        "accelerator_vendor": "apple" if "apple" in str(vendor).lower() else vendor,
        "accelerator_model": model,
        "accelerator_vram_gb": memory_gb,
        "accelerator_count": 1,
        "hardware_class": "apple_silicon",
        "memory_architecture": "unified_memory",
        "accelerator_api": "metal",
        "machine_model": hardware.get("machine_model"),
        "chip_type": hardware.get("chip_type"),
        "gpu_cores": gpu.get("sppci_cores"),
    }


def _detect_apple_silicon_fallback(hardware: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Detect an Apple Silicon host even when display profiling is unavailable.

    ``platform.machine()`` can report ``x86_64`` for a Python process translated
    by Rosetta. The host-owned ``hw.optional.arm64`` sysctl remains authoritative
    for the machine architecture and avoids classifying that host as CPU-only.
    """
    if platform.system().lower() != "darwin" or _run_command(["sysctl", "-n", "hw.optional.arm64"]) != "1":
        return None
    hardware = hardware or {}
    chip_type = hardware.get("chip_type") or _run_command(["sysctl", "-n", "machdep.cpu.brand_string"])
    model = chip_type or "Apple Silicon"
    return {
        "accelerator_type": "unified_memory_gpu",
        "accelerator_vendor": "apple",
        "accelerator_model": model,
        "accelerator_vram_gb": _parse_gb(str(hardware.get("physical_memory") or "")) or _detect_memory_gb(),
        "accelerator_count": 1,
        "hardware_class": "apple_silicon",
        "memory_architecture": "unified_memory",
        "accelerator_api": "metal",
        "machine_model": hardware.get("machine_model") or _detect_machine_model(),
        "chip_type": chip_type,
        "gpu_cores": None,
    }


def _default_accelerator_payload() -> Dict[str, Any]:
    """Return the fallback accelerator payload when no accelerator is detected."""
    return {
        "accelerator_type": "cpu",
        "accelerator_vendor": None,
        "accelerator_model": None,
        "accelerator_vram_gb": None,
        "accelerator_count": 0,
        "hardware_class": "cpu_only",
        "memory_architecture": "system_memory",
        "accelerator_api": None,
    }


def _normalize_accelerator_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Backfill normalized hardware fields so older detector payloads still compare well."""
    normalized = dict(payload or {})
    accelerator_type = normalized.get("accelerator_type")
    vendor = str(normalized.get("accelerator_vendor") or "").lower()
    memory_architecture = normalized.get("memory_architecture")
    hardware_class = normalized.get("hardware_class")
    accelerator_api = normalized.get("accelerator_api")

    if not hardware_class:
        if vendor == "nvidia":
            hardware_class = "nvidia_gpu"
        elif vendor == "amd":
            hardware_class = "amd_gpu"
        elif vendor == "apple":
            hardware_class = "apple_silicon"
        elif vendor == "intel" and accelerator_type == "gpu":
            hardware_class = "intel_gpu"
        elif accelerator_type == "cpu":
            hardware_class = "cpu_only"
    if not memory_architecture:
        if hardware_class == "apple_silicon":
            memory_architecture = "unified_memory"
        elif hardware_class in ("nvidia_gpu", "amd_gpu", "intel_gpu"):
            memory_architecture = "discrete_vram"
        elif accelerator_type == "cpu":
            memory_architecture = "system_memory"
    if not accelerator_api:
        if hardware_class == "nvidia_gpu":
            accelerator_api = "cuda"
        elif hardware_class == "amd_gpu":
            accelerator_api = "rocm"
        elif hardware_class == "apple_silicon":
            accelerator_api = "metal"
        elif hardware_class == "intel_gpu":
            accelerator_api = "vulkan"

    normalized["hardware_class"] = hardware_class
    normalized["memory_architecture"] = memory_architecture
    normalized["accelerator_api"] = accelerator_api
    return normalized


def _load_host_environment_override() -> Optional[Dict[str, Any]]:
    """Load an optional host-side environment snapshot passed into a containerized runner."""
    snapshot_path = os.environ.get("INFERGRADE_HOST_ENVIRONMENT_PATH")
    if not snapshot_path or not os.path.isfile(snapshot_path):
        return None
    try:
        with open(snapshot_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _hardware_label(value):
    """Keep a bounded reported model name; never use serials or placeholder labels."""
    if not isinstance(value, str):
        return None
    value = value.rstrip("\x00").strip()
    if not value or len(value) > 256 or any(ord(ch) < 32 or 127 <= ord(ch) <= 159 for ch in value):
        return None
    if value.casefold() in {"none", "unknown", "not specified", "default string", "system product name", "to be filled by o.e.m.", "to be filled by oem"}:
        return None
    return value


def _read_hardware_text(path, limit=4096):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read(limit)
    except OSError:
        return None


def _windows_registry_model(kind):
    """Read only two OS-reported model labels, without launching PowerShell."""
    fields = {
        "cpu": (r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString"),
        "machine": (r"HARDWARE\DESCRIPTION\System\BIOS", "SystemProductName"),
    }
    if kind not in fields:
        raise ValueError("Unsupported hardware model field.")
    try:
        import winreg
        path, name = fields[kind]
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path, 0,
                            winreg.KEY_QUERY_VALUE | winreg.KEY_WOW64_64KEY) as key:
            value, value_type = winreg.QueryValueEx(key, name)
        return _hardware_label(value) if value_type == winreg.REG_SZ else None
    except (ImportError, OSError, UnicodeError):
        return None


def _windows_model_probe(class_name, property_name):
    # Fixed callers below query model names only: no serial, UUID, account or network fields.
    script = "(Get-CimInstance -ClassName %s -ErrorAction Stop | Select-Object -First 1).%s" % (class_name, property_name)
    try:
        result = subprocess.run(["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", script], check=True, capture_output=True, text=True, timeout=5)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "value": None}
    except (OSError, subprocess.SubprocessError):
        return {"status": "command_unavailable", "value": None}
    except UnicodeError:
        return {"status": "unreadable_output", "value": None}
    value = _hardware_label(result.stdout)
    return {"status": "available" if value else "missing_or_placeholder", "value": value}


def _windows_model(class_name, property_name):
    return _windows_model_probe(class_name, property_name)["value"]


def _detect_cpu_model() -> str:
    """Capture a reported CPU brand, retaining the architecture fallback when unavailable."""
    system = platform.system().lower()
    if system == "darwin":
        brand = _hardware_label(_run_command(["sysctl", "-n", "machdep.cpu.brand_string"]))
        if brand:
            return brand
    elif system == "linux":
        cpuinfo = _read_hardware_text("/proc/cpuinfo", 65536) or ""
        for line in cpuinfo.splitlines():
            key, separator, value = line.partition(":")
            if separator and key.strip().casefold() in {"model name", "hardware"}:
                brand = _hardware_label(value)
                if brand:
                    return brand
    elif system == "windows":
        brand = _windows_registry_model("cpu") or _windows_model("Win32_Processor", "Name")
        if brand:
            return brand
    return platform.processor() or platform.machine()


def _detect_machine_model() -> Optional[str]:
    """Capture reported hardware model names without substituting an invented identity."""
    system = platform.system().lower()
    if system == "darwin":
        return _hardware_label(_run_command(["sysctl", "-n", "hw.model"]))
    if system == "windows":
        return _windows_registry_model("machine") or _windows_model("Win32_ComputerSystem", "Model")
    if system == "linux":
        for path in ("/sys/devices/virtual/dmi/id/product_name", "/proc/device-tree/model"):
            name = _hardware_label(_read_hardware_text(path))
            if name:
                return name
    return None


def _detect_cpu_architecture() -> str:
    """Return host CPU architecture, correcting Rosetta process translation."""
    process_architecture = platform.machine()
    if platform.system().lower() == "darwin" and _run_command(["sysctl", "-n", "hw.optional.arm64"]) == "1":
        return "arm64"
    return process_architecture


def _detect_process_translation() -> Optional[str]:
    """Describe a known process translation layer without inferring one."""
    if platform.system().lower() != "darwin":
        return None
    if _run_command(["sysctl", "-n", "sysctl.proc_translated"]) == "1":
        return "rosetta_2"
    return None


def _vulkan_execution_expected(execution_mode: str) -> bool:
    """Only report a Vulkan GPU when native runs can actually execute on it.

    Containers never use the managed Vulkan build, and an explicit CPU (or other)
    accelerator choice or an installed non-Vulkan runtime means the run executes
    elsewhere; labelling it amd_gpu/intel_gpu would present CPU work as GPU evidence.
    """
    if execution_mode != "local_native":
        return False
    override = os.environ.get("INFERGRADE_ACCELERATOR", "").strip().lower()
    if override in ("cuda", "metal", "cpu"):
        return False
    from infergrade.runtimes import selected_llama_cpp_runtime

    selected_accelerator = (selected_llama_cpp_runtime() or {}).get("accelerator")
    return selected_accelerator in (None, "vulkan")


def capture_environment(execution_mode: str) -> Dict[str, Any]:
    """Capture hardware and OS facts for a InferGrade run."""
    gpu = _normalize_accelerator_payload(
        _detect_nvidia_gpu()
        or _detect_amd_gpu()
        or _detect_apple_silicon_gpu()
        or (_detect_vulkan_gpu() if _vulkan_execution_expected(execution_mode) else None)
        or _default_accelerator_payload()
    )
    environment_class = {
        "local_container": "local_workstation",
        "local_native": "local_workstation",
        "cloud_container": "cloud_vm",
        "manual_external": "external_environment",
    }.get(execution_mode, "unknown")
    payload = {
        "environment_class": environment_class,
        "accelerator_type": gpu["accelerator_type"],
        "accelerator_vendor": gpu["accelerator_vendor"],
        "accelerator_model": gpu["accelerator_model"],
        "accelerator_vram_gb": gpu["accelerator_vram_gb"],
        "accelerator_count": gpu["accelerator_count"],
        "hardware_class": gpu.get("hardware_class"),
        "memory_architecture": gpu.get("memory_architecture"),
        "accelerator_api": gpu.get("accelerator_api"),
        "cpu_model": _detect_cpu_model(),
        "cpu_architecture": _detect_cpu_architecture(),
        "process_architecture": platform.machine(),
        "process_translation": _detect_process_translation(),
        "cpu_core_count": os.cpu_count(),
        "memory_gb": _detect_memory_gb(),
        "os": "%s-%s" % (platform.system().lower(), platform.release()),
        "kernel_version": platform.version(),
        "machine_model": _detect_machine_model(),
        "driver_versions": {},
        "container_runtime": "docker" if os.path.exists("/.dockerenv") else None,
    }
    if gpu.get("driver_versions"):
        payload["driver_versions"] = gpu["driver_versions"]
    for key in ("accelerator_devices", "accelerator_vram_total_gb"):
        if key in gpu:
            payload[key] = gpu[key]
    if gpu.get("machine_model"):
        payload["machine_model"] = gpu["machine_model"]
    if gpu.get("chip_type"):
        payload["chip_type"] = gpu["chip_type"]
    if gpu.get("gpu_cores"):
        payload["gpu_cores"] = gpu["gpu_cores"]
    docker_version = _run_command(["docker", "--version"])
    if docker_version:
        payload["docker_version"] = docker_version
    host_override = _load_host_environment_override()
    if host_override:
        payload.update(host_override)
        payload["environment_class"] = environment_class
    # Process translation is execution context, not hardware identity. Excluding
    # it preserves one hardware id when the same Mac alternates between native
    # and Rosetta Python processes.
    hardware_identity = dict(payload)
    hardware_identity.pop("process_architecture", None)
    hardware_identity.pop("process_translation", None)
    payload["hardware_id"] = "hw_%s" % stable_hash(hardware_identity)
    return payload
