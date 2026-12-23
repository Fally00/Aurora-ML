"""Fast single-call Windows process table via NtQuerySystemInformation.

Avoids psutil's Windows O(N^2) fallback where querying ppid/cpu_percent/memory/handles
across ~400 processes repeats NtQuerySystemInformation once per protected process
(~1-5 seconds per poll). A single NtQuerySystemInformation(SystemProcessInformation)
call returns all processes in ~7-10 ms.
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

LOGGER = logging.getLogger(__name__)

_FILETIME_EPOCH_DIFF_100NS = 116444736000000000  # 1601-01-01 to 1970-01-01 in 100ns ticks
_SYSTEM_PROCESS_INFORMATION_CLASS = 5
_STATUS_INFO_LENGTH_MISMATCH = 0xC0000004


@dataclass(slots=True)
class WinProcEntry:
    """Single process entry decoded from SYSTEM_PROCESS_INFORMATION."""

    pid: int
    ppid: int
    name: str
    create_time: float
    cpu_time_s: float
    rss_mb: float
    num_threads: int
    num_handles: int


if os.name == "nt":
    from ctypes import wintypes

    class _UNICODE_STRING(ctypes.Structure):
        _fields_ = [
            ("Length", wintypes.USHORT),
            ("MaximumLength", wintypes.USHORT),
            ("Buffer", ctypes.c_void_p),
        ]

    class _SYSTEM_PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("NextEntryOffset", wintypes.ULONG),
            ("NumberOfThreads", wintypes.ULONG),
            ("WorkingSetPrivateSize", ctypes.c_int64),
            ("HardFaultCount", wintypes.ULONG),
            ("NumberOfThreadsHighWatermark", wintypes.ULONG),
            ("CycleTime", ctypes.c_uint64),
            ("CreateTime", ctypes.c_int64),
            ("UserTime", ctypes.c_int64),
            ("KernelTime", ctypes.c_int64),
            ("ImageName", _UNICODE_STRING),
            ("BasePriority", ctypes.c_long),
            ("UniqueProcessId", ctypes.c_void_p),
            ("InheritedFromUniqueProcessId", ctypes.c_void_p),
            ("HandleCount", wintypes.ULONG),
            ("SessionId", ctypes.c_ulong),
            ("UniqueProcessKey", ctypes.c_size_t),
            ("PeakVirtualSize", ctypes.c_size_t),
            ("VirtualSize", ctypes.c_size_t),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
        ]

    _NTDLL: Any = ctypes.WinDLL("ntdll")
    _BUF_SIZE_HINT = 1024 * 1024
else:
    _NTDLL = None
    _BUF_SIZE_HINT = 0


def snapshot_windows_processes() -> Optional[list[WinProcEntry]]:
    """Query all Windows processes in one kernel call, or return None if unavailable."""
    global _BUF_SIZE_HINT
    if os.name != "nt" or _NTDLL is None:
        return None
    try:
        size = max(_BUF_SIZE_HINT, 512 * 1024)
        ret_len = ctypes.c_ulong(0)
        buf = ctypes.create_string_buffer(size)
        for _ in range(8):
            status = _NTDLL.NtQuerySystemInformation(
                _SYSTEM_PROCESS_INFORMATION_CLASS,
                buf,
                size,
                ctypes.byref(ret_len),
            )
            if (status & 0xFFFFFFFF) == _STATUS_INFO_LENGTH_MISMATCH:
                size = max(size * 2, int(ret_len.value) + 65536)
                buf = ctypes.create_string_buffer(size)
                continue
            if status != 0:
                LOGGER.debug("NtQuerySystemInformation failed with status=0x%x", status & 0xFFFFFFFF)
                return None
            _BUF_SIZE_HINT = max(_BUF_SIZE_HINT, size)
            break
        else:
            return None

        base = ctypes.addressof(buf)
        offset = 0
        out: list[WinProcEntry] = []
        while True:
            spi = _SYSTEM_PROCESS_INFORMATION.from_address(base + offset)
            pid = int(spi.UniqueProcessId or 0)
            ppid = int(spi.InheritedFromUniqueProcessId or 0)
            if spi.ImageName.Buffer and spi.ImageName.Length:
                name = ctypes.wstring_at(spi.ImageName.Buffer, spi.ImageName.Length // 2)
            else:
                name = "System Idle Process" if pid == 0 else "System"
            raw_ct = int(spi.CreateTime)
            create_time = (
                (raw_ct - _FILETIME_EPOCH_DIFF_100NS) / 1e7
                if raw_ct > _FILETIME_EPOCH_DIFF_100NS
                else 0.0
            )
            cpu_time_s = (int(spi.UserTime) + int(spi.KernelTime)) / 1e7
            rss_mb = float(spi.WorkingSetSize) / (1024 ** 2)
            out.append(
                WinProcEntry(
                    pid=pid,
                    ppid=ppid,
                    name=name,
                    create_time=create_time,
                    cpu_time_s=cpu_time_s,
                    rss_mb=rss_mb,
                    num_threads=int(spi.NumberOfThreads),
                    num_handles=int(spi.HandleCount),
                )
            )
            if spi.NextEntryOffset == 0:
                break
            offset += int(spi.NextEntryOffset)
        return out
    except Exception as exc:
        LOGGER.debug("Fast Windows process snapshot unavailable, falling back to psutil: %s", exc)
        return None


class WinCpuDeltaTracker:
    """Computes normalized per-process CPU% across consecutive WinProcEntry snapshots."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._prev: dict[tuple[int, int], tuple[float, float]] = {}

    def compute_cpu_percents(
        self,
        entries: list[WinProcEntry],
        *,
        logical_cpus: int,
    ) -> dict[int, float]:
        """Return pid -> CPU% normalized to total logical CPU capacity (0.0..100.0)."""
        now = time.monotonic()
        denom_cpus = max(int(logical_cpus or 1), 1)
        next_prev: dict[tuple[int, int], tuple[float, float]] = {}
        pcts: dict[int, float] = {}
        with self._lock:
            for e in entries:
                key = (e.pid, int(e.create_time))
                prev = self._prev.get(key)
                cpu_pct = 0.0
                if prev is not None:
                    prev_wall, prev_cpu = prev
                    dt = now - prev_wall
                    if dt > 0.01:
                        dcpu = max(0.0, e.cpu_time_s - prev_cpu)
                        cpu_pct = min((dcpu / dt) * 100.0 / denom_cpus, 100.0)
                pcts[e.pid] = cpu_pct
                next_prev[key] = (now, e.cpu_time_s)
            self._prev = next_prev
        return pcts
