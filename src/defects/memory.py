"""Memory reporting and a watchdog that stops a run before the OOM killer takes the session down.

The dev clip decodes to 2.3 GiB as uint8 and 9.2 GiB as float32 against ~15 GiB of RAM, so stages must
stream. Nothing here is needed for correctness; it makes memory problems visible and fatal early.
Linux only (/proc), which is the WSL2 target.
"""

from __future__ import annotations

import os
import resource
import signal
import subprocess
import threading
import time

GIB = 2**30


def meminfo() -> dict:
    """System memory in GiB from /proc/meminfo. `available` already counts reclaimable page cache."""
    kib = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":")
            kib[k] = int(v.split()[0])
    g = lambda k: kib[k] * 1024 / GIB  # noqa: E731
    return {"total": g("MemTotal"), "available": g("MemAvailable"), "free": g("MemFree"),
            "swap_free": g("SwapFree")}


def free_h() -> str:
    """The literal output of `free -h`, for run logs."""
    return subprocess.run(["free", "-h"], capture_output=True, text=True, check=True).stdout.rstrip()


def rss_mib() -> float:
    """Current resident set size of this process (anonymous + mapped file pages), MiB."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return float("nan")


def peak_rss_mib(children: bool = False) -> float:
    """High-water-mark RSS of this process (or of its waited-for children), MiB."""
    who = resource.RUSAGE_CHILDREN if children else resource.RUSAGE_SELF
    return resource.getrusage(who).ru_maxrss / 1024  # Linux reports KiB


class MemoryGuard:
    """Sample system MemAvailable in a thread and SIGINT this process if it drops below a floor.

    Works for the whole process tree (forked pool workers included) because it watches the system, not one
    process. After the block, `min_available_gib` is the lowest value seen and `peak_used_gib` is
    total - min_available, i.e. the most memory the machine was under pressure from during the run.
    """

    def __init__(self, min_available_gib: float = 2.0, interval_s: float = 0.5, label: str = ""):
        self.floor, self.interval, self.label = min_available_gib, interval_s, label
        self.total = meminfo()["total"]
        self.min_available_gib = meminfo()["available"]
        self.tripped = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    @property
    def peak_used_gib(self) -> float:
        return self.total - self.min_available_gib

    def _run(self):
        while not self._stop.wait(self.interval):
            avail = meminfo()["available"]
            self.min_available_gib = min(self.min_available_gib, avail)
            if avail < self.floor and not self.tripped:
                self.tripped = True
                print(f"\nMemoryGuard{' ' + self.label if self.label else ''}: MemAvailable {avail:.2f} GiB < "
                      f"floor {self.floor:.2f} GiB; interrupting before the OOM killer does", flush=True)
                os.kill(os.getpid(), signal.SIGINT)  # a real signal, so it wakes a main thread blocked in a pool

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.min_available_gib = min(self.min_available_gib, meminfo()["available"])
        return False

    def summary(self) -> str:
        return (f"system memory: lowest MemAvailable {self.min_available_gib:.2f} GiB of {self.total:.1f} GiB "
                f"(peak pressure {self.peak_used_gib:.2f} GiB), floor {self.floor:.1f} GiB, "
                f"{'TRIPPED' if self.tripped else 'not tripped'}")


def timed(label: str):
    """`with timed("x") as t:` then `t.s` is the wall time in seconds."""

    class _T:
        def __enter__(self):
            self.t0 = time.time()
            return self

        def __exit__(self, *exc):
            self.s = time.time() - self.t0
            print(f"  [{label}: {self.s:.1f}s]", flush=True)
            return False

    return _T()
