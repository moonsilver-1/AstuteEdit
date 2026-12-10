"""Zero-dependency hardware, thermal, and board-level power/energy telemetry
for ARM64 edge gateways (Raspberry Pi 5B, NVIDIA Jetson Orin Nano) and x86 hosts.

Supported zero-sudo power sensors:
  1. NVIDIA Jetson Orin Nano / Xavier / Nano:
       INA3221 sysfs hwmon rails (`/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*`)
       reporting `VDD_IN` (total module power), `VDD_CPU_GPU_CV`, and `VDD_SOC`.
  2. Raspberry Pi 5B (BCM2712 + DA9091 PMIC):
       `vcgencmd pmic_read_adc` paired current/voltage rails (`*_A`, `*_V`),
       reporting regulated PMIC sum power and `VDD_CORE` SoC rail power.
  3. Graceful fallback (`available=False`) on desktop/Windows hosts without
     board-level power sensors.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


def _read_text_safe(path: Path) -> Optional[str]:
    try:
        if path.exists():
            return path.read_text(encoding="utf-8", errors="ignore").replace("\x00", "").strip()
    except Exception:
        pass
    return None


def _run_cmd_safe(cmd: List[str], timeout: float = 2.0) -> Optional[str]:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=timeout)
        return out.decode("utf-8", errors="ignore").strip()
    except Exception:
        return None


def detect_hardware_profile() -> Dict[str, Any]:
    """Collect detailed platform, SoC, memory, clock, and board metadata."""
    arch = platform.machine() or "unknown"
    os_name = f"{platform.system()} {platform.release()}"
    cpu_model = platform.processor() or arch

    cpuinfo_txt = _read_text_safe(Path("/proc/cpuinfo"))
    if cpuinfo_txt:
        for key in ("Model", "model name", "Hardware"):
            found = None
            for line in cpuinfo_txt.splitlines():
                if line.startswith(key) and ":" in line:
                    found = line.split(":", 1)[1].strip()
                    break
            if found:
                cpu_model = found
                break

    dt_model = _read_text_safe(Path("/proc/device-tree/model"))
    tegra_release = _read_text_safe(Path("/etc/nv_tegra_release"))

    board_name = dt_model or cpu_model
    lower_board = (board_name + " " + (tegra_release or "")).lower()

    if "orin nano" in lower_board:
        board_tag = "jetson_orin_nano"
    elif "jetson" in lower_board or "tegra" in lower_board or tegra_release is not None:
        board_tag = "jetson_arm64"
    elif "raspberry pi 5" in lower_board:
        board_tag = "rpi5b"
    elif "raspberry pi 4" in lower_board:
        board_tag = "rpi4b"
    elif "raspberry pi" in lower_board:
        board_tag = "rpi_arm64"
    elif arch.lower() in ("aarch64", "arm64"):
        board_tag = "arm64_generic"
    else:
        board_tag = f"{platform.system().lower()}_{arch.lower()}"

    ram_total_gb: Optional[float] = None
    try:
        import psutil

        ram_total_gb = round(psutil.virtual_memory().total / (1024.0 ** 3), 2)
    except Exception:
        meminfo = _read_text_safe(Path("/proc/meminfo"))
        if meminfo:
            m = re.search(r"MemTotal:\s+(\d+)\s+kB", meminfo)
            if m:
                ram_total_gb = round(int(m.group(1)) / (1024.0 ** 2), 2)

    governor = _read_text_safe(Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"))
    cur_freq_khz = _read_text_safe(Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"))
    max_freq_khz = _read_text_safe(Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq"))

    info: Dict[str, Any] = {
        "board_tag": board_tag,
        "board_model": board_name,
        "arch": arch,
        "os": os_name,
        "cpu_model": cpu_model,
        "cpu_cores_logical": os.cpu_count() or 1,
        "ram_total_gb": ram_total_gb,
        "cpu_governor": governor,
        "cpu_cur_mhz": round(int(cur_freq_khz) / 1000.0, 1) if (cur_freq_khz and cur_freq_khz.isdigit()) else None,
        "cpu_max_mhz": round(int(max_freq_khz) / 1000.0, 1) if (max_freq_khz and max_freq_khz.isdigit()) else None,
    }

    if tegra_release:
        info["l4t_release"] = tegra_release.splitlines()[0]
        nvp = _run_cmd_safe(["nvpmodel", "-q"])
        if nvp:
            info["jetson_nvpmodel"] = " | ".join(line.strip() for line in nvp.splitlines()[:2] if line.strip())

    if "raspberry pi" in lower_board:
        thr = _run_cmd_safe(["vcgencmd", "get_throttled"])
        if thr:
            info["rpi_throttled"] = thr
        clk = _run_cmd_safe(["vcgencmd", "measure_clock", "arm"])
        if clk and "=" in clk:
            try:
                info["rpi_arm_clock_mhz"] = round(int(clk.split("=", 1)[1]) / 1e6, 1)
            except Exception:
                pass

    return info


def read_soc_temperature_c() -> Optional[float]:
    """Read primary SoC temperature in degrees Celsius (Linux ARM/x86)."""
    # 1. Try thermal_zone sysfs (prefer cpu/soc/tj zones)
    tz_root = Path("/sys/class/thermal")
    if tz_root.exists():
        preferred: List[Tuple[int, float]] = []
        for tz in sorted(tz_root.glob("thermal_zone*")):
            t_raw = _read_text_safe(tz / "temp")
            if not t_raw:
                continue
            try:
                temp_c = float(t_raw) / 1000.0 if abs(float(t_raw)) > 200.0 else float(t_raw)
            except ValueError:
                continue
            if not (-20.0 <= temp_c <= 130.0):
                continue
            ztype = (_read_text_safe(tz / "type") or "").lower()
            if "cpu" in ztype or "tj" in ztype:
                prio = 0
            elif "soc" in ztype or "x86_pkg" in ztype or "core" in ztype:
                prio = 1
            else:
                prio = 2
            preferred.append((prio, temp_c))
        if preferred:
            preferred.sort(key=lambda x: x[0])
            return float(preferred[0][1])

    # 2. Fallback to Raspberry Pi vcgencmd
    out = _run_cmd_safe(["vcgencmd", "measure_temp"])
    if out:
        m = re.search(r"temp=([0-9.]+)", out)
        if m:
            return float(m.group(1))
    return None


def _find_ina3221_hwmon_dirs() -> List[Path]:
    """Locate Jetson INA3221 hwmon directories (zero-sudo sysfs)."""
    found: List[Path] = []
    for root in (
        Path("/sys/bus/i2c/drivers/ina3221"),
        Path("/sys/bus/i2c/drivers/ina3221x"),
    ):
        if root.exists():
            for hw in sorted(root.glob("*/hwmon/hwmon*")):
                if hw.is_dir():
                    found.append(hw)
    if not found:
        hw_root = Path("/sys/class/hwmon")
        if hw_root.exists():
            for hw in sorted(hw_root.glob("hwmon*")):
                name = (_read_text_safe(hw / "name") or "").lower()
                if "ina3221" in name:
                    found.append(hw)
    return found


def _read_jetson_ina3221_power() -> Optional[Dict[str, Any]]:
    """Read Jetson Orin Nano / Jetson INA3221 power rails in Watts."""
    dirs = _find_ina3221_hwmon_dirs()
    if not dirs:
        return None

    rails_w: Dict[str, float] = {}
    for hw in dirs:
        for idx in (1, 2, 3, 4):
            lbl = _read_text_safe(hw / f"in{idx}_label") or f"ch{idx}"
            v_str = _read_text_safe(hw / f"in{idx}_input")
            c_str = _read_text_safe(hw / f"curr{idx}_input")
            p_str = _read_text_safe(hw / f"power{idx}_input")
            if v_str is not None and c_str is not None:
                try:
                    w = (float(v_str) * float(c_str)) / 1e6  # mV * mA -> W
                    if w >= 0.0:
                        rails_w[lbl] = w
                        continue
                except ValueError:
                    pass
            if p_str is not None:
                try:
                    w = float(p_str) / 1e6  # uW -> W
                    if w >= 0.0:
                        rails_w[lbl] = w
                except ValueError:
                    pass

    if not rails_w:
        return None

    # Prefer total module input rail (`VDD_IN` on Orin Nano, `POM_5V_IN` on Nano)
    total_w: Optional[float] = None
    core_w: Optional[float] = None
    for k, v in rails_w.items():
        ku = k.upper()
        if ku in ("VDD_IN", "POM_5V_IN", "VIN_SYS_5V0", "VDD_SYS_5V"):
            total_w = v
        elif "CPU" in ku or "GPU" in ku:
            core_w = v if core_w is None else (core_w + v)

    if total_w is None:
        total_w = float(sum(rails_w.values()))

    return {
        "source": "jetson_ina3221_sysfs",
        "total_w": float(total_w),
        "core_w": float(core_w) if core_w is not None else None,
        "rails_w": rails_w,
    }


_RPI_CURR_RE = re.compile(r"^\s*([A-Za-z0-9_]+)_A\s+current\(\d+\)=([0-9.]+)A")
_RPI_VOLT_RE = re.compile(r"^\s*([A-Za-z0-9_]+)_V\s+volt\(\d+\)=([0-9.]+)V")


def _read_rpi5_pmic_power() -> Optional[Dict[str, Any]]:
    """Read Raspberry Pi 5B DA9091 PMIC ADC power rails via `vcgencmd pmic_read_adc`."""
    out = _run_cmd_safe(["vcgencmd", "pmic_read_adc"], timeout=1.5)
    if not out:
        return None

    currents: Dict[str, float] = {}
    voltages: Dict[str, float] = {}
    for line in out.splitlines():
        mc = _RPI_CURR_RE.match(line)
        if mc:
            currents[mc.group(1)] = float(mc.group(2))
            continue
        mv = _RPI_VOLT_RE.match(line)
        if mv:
            voltages[mv.group(1)] = float(mv.group(2))

    rails_w: Dict[str, float] = {}
    for name, amp in currents.items():
        if name in voltages:
            rails_w[name] = float(amp * voltages[name])

    if not rails_w:
        return None

    return {
        "source": "rpi5_pmic_adc_regulated_sum",
        "total_w": float(sum(rails_w.values())),
        "core_w": float(rails_w["VDD_CORE"]) if "VDD_CORE" in rails_w else None,
        "ext5v_v": float(voltages["EXT5V"]) if "EXT5V" in voltages else None,
        "rails_w": rails_w,
    }


def detect_power_sensor() -> Tuple[Optional[str], Optional[Callable[[], Optional[Dict[str, Any]]]]]:
    """Return `(sensor_name, reader_fn)` if a real board power sensor is available."""
    j = _read_jetson_ina3221_power()
    if j is not None:
        return j["source"], _read_jetson_ina3221_power
    r = _read_rpi5_pmic_power()
    if r is not None:
        return r["source"], _read_rpi5_pmic_power
    return None, None


class BackgroundTelemetrySampler:
    """Samples board power (W) and SoC temperature (C) on a lightweight thread."""

    def __init__(
        self,
        power_reader: Optional[Callable[[], Optional[Dict[str, Any]]]],
        interval_s: float = 0.10,
    ) -> None:
        self.power_reader = power_reader
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.total_w: List[float] = []
        self.core_w: List[float] = []
        self.temps_c: List[float] = []
        self.rails_acc: Dict[str, List[float]] = {}
        self.source: Optional[str] = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            if self.power_reader is not None:
                sample = self.power_reader()
                if sample is not None:
                    self.source = sample.get("source")
                    self.total_w.append(float(sample["total_w"]))
                    if sample.get("core_w") is not None:
                        self.core_w.append(float(sample["core_w"]))
                    for rk, rv in sample.get("rails_w", {}).items():
                        self.rails_acc.setdefault(rk, []).append(float(rv))
            t_c = read_soc_temperature_c()
            if t_c is not None:
                self.temps_c.append(t_c)
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

        out: Dict[str, Any] = {
            "available": len(self.total_w) > 0,
            "source": self.source,
            "n_samples": len(self.total_w),
        }
        if self.total_w:
            arr = np.asarray(self.total_w, dtype=np.float64)
            out["power_total_mean_w"] = float(np.mean(arr))
            out["power_total_std_w"] = float(np.std(arr))
            out["power_total_max_w"] = float(np.max(arr))
        if self.core_w:
            carr = np.asarray(self.core_w, dtype=np.float64)
            out["power_core_mean_w"] = float(np.mean(carr))
        if self.rails_acc:
            out["rails_mean_w"] = {k: float(np.mean(v)) for k, v in self.rails_acc.items()}
        if self.temps_c:
            tarr = np.asarray(self.temps_c, dtype=np.float64)
            out["temp_mean_c"] = float(np.mean(tarr))
            out["temp_peak_c"] = float(np.max(tarr))
        return out


def measure_idle_telemetry(
    power_reader: Optional[Callable[[], Optional[Dict[str, Any]]]],
    duration_s: float = 3.0,
) -> Dict[str, Any]:
    """Measure idle baseline board power (W) and SoC temperature (C)."""
    sampler = BackgroundTelemetrySampler(power_reader, interval_s=0.10)
    sampler.start()
    time.sleep(max(0.5, duration_s))
    return sampler.stop()


def measure_sustained_power_and_energy(
    fn: Callable[..., Any],
    args: tuple,
    power_reader: Optional[Callable[[], Optional[Dict[str, Any]]]],
    idle_power_w: Optional[float] = None,
    duration_s: float = 3.5,
    sync_fn: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Run `fn(*args)` continuously for `duration_s` while sampling board power,
    computing both total and incremental energy per inference tick (mJ/tick).

    Note: 1 Watt * 1 millisecond = 1 millijoule (mJ).
    """
    if power_reader is None:
        return {"available": False, "source": None}

    # Short warm-up to reach steady thermal/DVFS state
    for _ in range(15):
        _ = fn(*args)
    if sync_fn is not None:
        sync_fn()

    sampler = BackgroundTelemetrySampler(power_reader, interval_s=0.10)
    sampler.start()
    t0 = time.perf_counter()
    iters = 0
    while (time.perf_counter() - t0) < duration_s:
        _ = fn(*args)
        if sync_fn is not None:
            sync_fn()
        iters += 1
    elapsed_s = time.perf_counter() - t0
    stats = sampler.stop()

    mean_ms = (elapsed_s * 1000.0) / max(1, iters)
    stats["sustained_iters"] = iters
    stats["sustained_elapsed_s"] = float(elapsed_s)
    stats["sustained_mean_ms"] = float(mean_ms)
    stats["throughput_hz"] = float(iters / max(1e-9, elapsed_s))

    if stats.get("available"):
        p_tot = float(stats["power_total_mean_w"])
        stats["energy_total_mj_per_tick"] = float(p_tot * mean_ms)
        if idle_power_w is not None:
            p_delta = max(0.0, p_tot - float(idle_power_w))
            stats["power_delta_w"] = float(p_delta)
            stats["energy_delta_mj_per_tick"] = float(p_delta * mean_ms)
    return stats
