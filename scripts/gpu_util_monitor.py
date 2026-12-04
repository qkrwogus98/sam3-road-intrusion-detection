#!/usr/bin/env python3
"""Sample GPU activity + memory where nvtop/btop don't work (e.g. Jetson AGX Thor).

Why this exists: on Jetson Thor / JetPack 7.0 (openrm driver) nvtop/btop don't
support the iGPU, and -- verified on a real Thor (deploy.md, 2026-06-22) --
`nvidia-smi` does NOT report GPU utilization there. tegrastats also dropped the
`GR3D_FREQ %` util column (it now prints only per-partition frequencies,
`GR3D_FREQ @[314,314,314]`). The signal that actually works on Thor is the
**VDD_GPU power rail** from tegrastats (idle ~6-8 W vs compute ~37 W), which is
exactly what the deploy run.sh polls.

So this tool tries, in order:
  1. tegrastats   -- Jetson/Thor: VDD_GPU power (mW) as the GPU-activity signal
                     + unified RAM. THE working source on Thor.
  2. nvml         -- desktop dGPU (and Thor IF a future nvidia-ml-py fixes it):
                     real utilization.gpu %.
  3. nvidia-smi   -- desktop dGPU fallback: utilization.gpu %.
Auto-detect skips any backend that yields neither a util % nor a power reading,
so the same script works on Thor and on the dev desktop.

Refs: NVIDIA Dev Forums "Missing GPU utilization (GR3D %) in tegrastats on JetPack
7.0 / Thor"; project deploy.md §5,§7 (real-Thor: nvidia-smi GPU check unavailable
-> tegrastats VDD_GPU power).

Usage:
  python scripts/gpu_util_monitor.py --interval-ms 500       # live, Ctrl-C -> summary
  python scripts/gpu_util_monitor.py --duration-sec 60 --csv gpu.csv
  python scripts/gpu_util_monitor.py --once                  # one snapshot
  python scripts/gpu_util_monitor.py --method nvidia-smi     # force a backend
  # wrap your own inference and get the stats for that span:
  #   from gpu_util_monitor import GPUMonitor
  #   with GPUMonitor(interval_ms=200) as mon: run_inference()
  #   print(mon.summary())
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Tuple

# (gpu_util_pct, mem_used_mb, mem_total_mb, gpu_power_mw); any field may be None.
# On Thor util is None and power carries the signal; on desktop power may be None.
Sample = Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]
_EMPTY: Sample = (None, None, None, None)


class TegrastatsBackend:
    """Jetson/Thor: parse tegrastats. GR3D no longer gives a util % on JetPack 7
    (openrm), so use the VDD_GPU power rail (mW) as the GPU-activity signal plus
    unified RAM. tegrastats streams continuously, so a reader thread keeps the
    latest parsed sample and sample() returns it."""
    name = "tegrastats"
    _RAM = re.compile(r"RAM (\d+)/(\d+)\s*MB")
    _PWR = re.compile(r"VDD_GPU\S*\s+(\d+)\s*mW")   # e.g. "VDD_GPU_SOC 6721mW/6721mW"

    def __init__(self, index: int = 0, interval_ms: int = 1000):
        self.device = "tegrastats (VDD_GPU power)"
        self._latest: Sample = _EMPTY
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._proc = subprocess.Popen(
            ["tegrastats", "--interval", str(max(100, interval_ms))],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        # block until the first line parses, else reject so auto-detect moves on
        deadline = time.time() + max(3.0, interval_ms / 1000.0 * 3)
        while time.time() < deadline and self.sample() == _EMPTY:
            time.sleep(0.05)
        if self.sample() == _EMPTY:
            self.close()
            raise RuntimeError("tegrastats produced no parseable RAM/VDD_GPU line")

    def _read(self) -> None:
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            used = total = power = None
            m = self._RAM.search(line)
            if m:
                used, total = float(m.group(1)), float(m.group(2))
            p = self._PWR.search(line)
            if p:
                power = float(p.group(1))
            with self._lock:
                self._latest = (None, used, total, power)

    def sample(self) -> Sample:
        with self._lock:
            return self._latest

    def close(self) -> None:
        self._stop.set()
        try:
            self._proc.terminate()
        except Exception:
            pass


class NVMLBackend:
    """Programmatic util via NVML (nvidia-ml-py). Works on desktop dGPU; on Thor
    only if a future nvidia-ml-py reports util (deploy.md notes it did not)."""
    name = "nvml"

    def __init__(self, index: int = 0, interval_ms: int = 1000):
        import pynvml  # nvidia-ml-py
        self._nv = pynvml
        pynvml.nvmlInit()
        self._h = pynvml.nvmlDeviceGetHandleByIndex(index)
        try:
            self.device = pynvml.nvmlDeviceGetName(self._h)
            if isinstance(self.device, bytes):
                self.device = self.device.decode()
        except Exception:
            self.device = f"cuda:{index}"
        self.sample()  # probe so auto-detect can reject a broken NVML

    def sample(self) -> Sample:
        u = self._nv.nvmlDeviceGetUtilizationRates(self._h)
        m = self._nv.nvmlDeviceGetMemoryInfo(self._h)
        try:
            power = self._nv.nvmlDeviceGetPowerUsage(self._h)  # mW
        except Exception:
            power = None
        return float(u.gpu), m.used / 1e6, m.total / 1e6, power

    def close(self) -> None:
        try:
            self._nv.nvmlShutdown()
        except Exception:
            pass


class SmiBackend:
    """Desktop dGPU fallback: parse `nvidia-smi` CSV. On Thor the util column is
    typically [N/A] (-> None), so auto-detect will skip this in favour of
    tegrastats."""
    name = "nvidia-smi"
    _QUERY = "utilization.gpu,memory.used,memory.total,power.draw"

    def __init__(self, index: int = 0, interval_ms: int = 1000):
        self._index = index
        self.device = "nvidia-smi"
        self.sample()  # probe; raises FileNotFoundError if smi is absent

    def sample(self) -> Sample:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={self._index}",
             f"--query-gpu={self._QUERY}", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]

        def num(tok: str) -> Optional[float]:
            try:
                return float(tok.strip())
            except ValueError:
                return None  # "[N/A]"

        parts = [p.strip() for p in out.split(",")]
        parts += [""] * (4 - len(parts))
        util, used, total, power_w = (num(parts[0]), num(parts[1]),
                                      num(parts[2]), num(parts[3]))
        power_mw = power_w * 1000.0 if power_w is not None else None
        return util, used, total, power_mw

    def close(self) -> None:
        pass


_BACKENDS = {"tegrastats": TegrastatsBackend, "nvml": NVMLBackend,
             "nvidia-smi": SmiBackend}


def make_backend(method: str = "auto", index: int = 0, interval_ms: int = 1000):
    """First backend whose probe yields a util OR power signal. Order puts the
    Thor-authoritative tegrastats first; on desktop it's absent so nvml/smi win."""
    order = (["tegrastats", "nvml", "nvidia-smi"] if method == "auto" else [method])
    errors = []
    for name in order:
        try:
            be = _BACKENDS[name](index, interval_ms)
        except Exception as exc:  # ImportError, NVMLError, FileNotFoundError, ...
            errors.append(f"{name}: {exc}")
            continue
        util, _used, _total, power = be.sample()
        if util is None and power is None:
            errors.append(f"{name}: no util/power signal (mem-only)")
            be.close()
            continue
        return be
    raise RuntimeError(
        "No usable GPU-activity backend. Tried -> " + " | ".join(errors)
        + "\nOn Jetson Thor ensure `tegrastats` is on PATH (it reports VDD_GPU "
        "power); on desktop `pip install nvidia-ml-py` or have `nvidia-smi`."
    )


@dataclass
class Stats:
    utils: List[float] = field(default_factory=list)
    powers: List[float] = field(default_factory=list)
    mem_peak_mb: float = 0.0
    mem_total_mb: Optional[float] = None
    n: int = 0

    def add(self, s: Sample) -> None:
        util, used, total, power = s
        self.n += 1
        if util is not None:
            self.utils.append(util)
        if power is not None:
            self.powers.append(power)
        if used is not None:
            self.mem_peak_mb = max(self.mem_peak_mb, used)
        if total is not None:
            self.mem_total_mb = total

    @staticmethod
    def _mmm(xs):
        return (min(xs), sum(xs) / len(xs), max(xs)) if xs else (None, None, None)

    def summary(self) -> dict:
        u = self._mmm(self.utils)
        p = self._mmm(self.powers)
        return {"samples": self.n,
                "util_min": u[0], "util_mean": u[1], "util_max": u[2],
                "power_min_mw": p[0], "power_mean_mw": p[1], "power_max_mw": p[2],
                "mem_peak_mb": self.mem_peak_mb or None, "mem_total_mb": self.mem_total_mb}


def _fmt_line(ts: str, s: Sample) -> str:
    util, used, total, power = s
    if util is not None:
        sig = f"util {util:5.0f}%"
    elif power is not None:
        sig = f"gpu_pwr {power/1000:5.1f}W"
    else:
        sig = "util   n/a"
    mem = (f"mem {used:7.0f}/{total:.0f}MB ({used/total*100:2.0f}%)"
           if used is not None and total else "mem n/a")
    return f"[{ts}] {sig} | {mem}"


def _print_summary(stats: Stats, backend_name: str) -> None:
    s = stats.summary()
    def f(x, suf=""):
        return "n/a" if x is None else f"{x:.0f}{suf}"
    print(f"\n--- GPU summary ({backend_name}, {s['samples']} samples) ---")
    if s["util_mean"] is not None:
        print(f"  util  min/mean/max : {f(s['util_min'],'%')} / "
              f"{f(s['util_mean'],'%')} / {f(s['util_max'],'%')}")
    if s["power_mean_mw"] is not None:
        def w(x):
            return "n/a" if x is None else f"{x/1000:.1f}W"
        print(f"  gpu power min/mean/max : {w(s['power_min_mw'])} / "
              f"{w(s['power_mean_mw'])} / {w(s['power_max_mw'])}  "
              f"(idle vs load = GPU-busy signal on Thor)")
    print(f"  mem   peak/total   : {f(s['mem_peak_mb'],' MB')} / {f(s['mem_total_mb'],' MB')}")


class GPUMonitor:
    """Background sampler usable as a context manager around your own code:
        with GPUMonitor(interval_ms=200) as mon: run_inference()
        print(mon.summary())   # util/power min/mean/max + peak mem over that span
    """
    def __init__(self, interval_ms: int = 500, method: str = "auto", index: int = 0):
        self._interval = max(0.02, interval_ms / 1000.0)
        self._backend = make_backend(method, index, interval_ms)
        self._stats = Stats()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._stats.add(self._backend.sample())
            except Exception:
                pass
            self._stop.wait(self._interval)

    def __enter__(self) -> "GPUMonitor":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._backend.close()

    def summary(self) -> dict:
        return self._stats.summary()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interval-ms", type=int, default=1000, help="sample period (ms)")
    ap.add_argument("--duration-sec", type=float, default=0.0,
                    help="stop after N seconds (0 = until Ctrl-C)")
    ap.add_argument("--method", choices=["auto", "tegrastats", "nvml", "nvidia-smi"],
                    default="auto")
    ap.add_argument("--gpu", type=int, default=0, help="GPU index")
    ap.add_argument("--csv", type=str, default=None, help="append every sample to this CSV")
    ap.add_argument("--once", action="store_true", help="print one snapshot and exit")
    args = ap.parse_args()

    backend = make_backend(args.method, args.gpu, args.interval_ms)
    print(f"[gpu_util_monitor] backend={backend.name} device={backend.device}", flush=True)

    if args.once:
        s = backend.sample()
        print(_fmt_line(datetime.now().strftime("%H:%M:%S"), s))
        backend.close()
        return

    interval = max(0.02, args.interval_ms / 1000.0)
    stats = Stats()
    csv_f = open(args.csv, "a") if args.csv else None
    if csv_f and csv_f.tell() == 0:
        csv_f.write("unix_time,util_pct,mem_used_mb,mem_total_mb,power_mw\n")

    start = time.time()
    try:
        while True:
            util, used, total, power = backend.sample()
            stats.add((util, used, total, power))
            now = time.time()
            print(_fmt_line(datetime.fromtimestamp(now).strftime("%H:%M:%S"),
                            (util, used, total, power)), flush=True)
            if csv_f:
                def c(x):
                    return "" if x is None else round(x, 1)
                csv_f.write(f"{now:.3f},{c(util)},{c(used)},{c(total)},{c(power)}\n")
                csv_f.flush()
            if args.duration_sec and (now - start) >= args.duration_sec:
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        pass
    finally:
        if csv_f:
            csv_f.close()
        _print_summary(stats, backend.name)
        backend.close()


if __name__ == "__main__":
    sys.exit(main())
