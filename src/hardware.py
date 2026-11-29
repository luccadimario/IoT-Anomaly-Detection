"""Record the hardware/software profile of this machine to results/hardware.json."""
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def _read(path, default=None):
    try:
        return Path(path).read_text().strip().strip("\x00")
    except OSError:
        return default


def _cmd(args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_temp_c():
    t = _read("/sys/class/thermal/thermal_zone0/temp")
    return int(t) / 1000 if t else None


def cpu_freq_mhz(cpu=0):
    f = _read(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
    return int(f) / 1000 if f else None


def governor(cpu=0):
    return _read(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor")


def profile():
    import psutil

    os_release = dict(
        line.split("=", 1) for line in (_read("/etc/os-release", "") or "").splitlines() if "=" in line
    )
    cpuinfo = _read("/proc/cpuinfo", "")
    soc = None
    for line in cpuinfo.splitlines():
        if line.startswith(("Model name", "Hardware")):
            soc = line.split(":", 1)[1].strip()
    return {
        "pi_model": _read("/proc/device-tree/model"),
        "soc": "BCM2712 (Cortex-A76)" if "Pi 5" in (_read("/proc/device-tree/model") or "") else soc,
        "cpu_model": soc,
        "cpu_count": os.cpu_count(),
        "cpu_max_mhz": int(_read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq", "0")) / 1000,
        "cpu_min_mhz": int(_read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_min_freq", "0")) / 1000,
        "ram_total_mb": round(psutil.virtual_memory().total / 2**20),
        "os": os_release.get("PRETTY_NAME", "").strip('"'),
        "kernel": platform.release(),
        "arch": platform.machine(),
        "python": sys.version.split()[0],
        "cpu_governor": governor(),
        "cpu_freq_mhz_now": cpu_freq_mhz(),
        "idle_temp_c": cpu_temp_c(),
        "throttled": _cmd(["vcgencmd", "get_throttled"]),
    }


if __name__ == "__main__":
    out = Path("results/hardware.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    p = profile()
    out.write_text(json.dumps(p, indent=2))
    print(json.dumps(p, indent=2))
