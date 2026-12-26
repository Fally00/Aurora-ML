"""Read-only, bounded, cached Windows & host status query tools for Aurora Assistant.

Zero shell execution for the LLM: every collector uses safe stdlib/psutil/Win32 APIs
(or fixed-arg read-only queries with short timeouts), sanitizes untrusted strings,
and caches results briefly so repeated chat turns stay fast (< 2s).
"""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

import psutil

from aurora.health import get_health_registry
from aurora.response.audit import AuditLog

_TAG_ESCAPE_RE = re.compile(r"</?\s*UNTRUSTED_TELEMETRY\s*>", re.IGNORECASE)
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

_CRITICAL_WINDOWS_SERVICES: tuple[str, ...] = (
    "WinDefend",
    "EventLog",
    "MpsSvc",
    "wscsvc",
    "Dnscache",
    "Schedule",
    "SecurityHealthService",
)

# Topic intent regexes -> only requested status slices are fetched & injected into context.
_TOPIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("startup", re.compile(r"(?i)\b(startup|autorun|boot\s+apps?|run\s+keys?|persistence|login\s+items?)\b")),
    ("listening_ports", re.compile(r"(?i)\b(listening|open\s+ports?|ports?\s+open|listeners?|sockets?)\b")),
    ("network_adapters", re.compile(r"(?i)\b(adapters?|wifi|wi-fi|ethernet|interfaces?|ip\s+address|my\s+ip|nics?)\b")),
    ("storage_volumes", re.compile(r"(?i)\b(volumes?|drives?|partitions?|free\s+space|disk\s+space|storage|ssd|nvme)\b")),
    ("services", re.compile(r"(?i)\b(services?|windefend|mpssvc|eventlog\s+service|background\s+services?)\b")),
    ("firewall_defender", re.compile(r"(?i)\b(firewall|defender|antivirus|real-?time\s+protection|blocked\s+ips?|netsh|rules?)\b")),
    ("health_audit", re.compile(r"(?i)\b(audit\s+chain|audit\s+log|verify\s+audit|integrity|sensor\s+health|component\s+health|drift\s+freeze|frozen\s+workload)\b")),
    ("battery_uptime", re.compile(r"(?i)\b(battery|charging|power|uptime|boot\s+time|restarted)\b")),
)


def _san(value: Any, max_len: int = 120) -> str:
    text = str(value or "")
    text = _CTRL_RE.sub("", text)
    text = _TAG_ESCAPE_RE.sub("[redacted-tag]", text)
    text = " ".join(text.split())
    return text[: max_len - 1] + "…" if len(text) > max_len else text


def detect_status_topics(question: str) -> list[str]:
    """Return ordered list of read-only status topics requested by ``question``."""
    q = (question or "").strip()
    if not q:
        return []
    return [name for name, pat in _TOPIC_PATTERNS if pat.search(q)]


def collect_startup_entries(limit: int = 15) -> dict[str, Any]:
    """Read-only snapshot of Windows Run/RunOnce registry entries and Startup folder."""
    entries: list[dict[str, str]] = []
    if os.name == "nt":
        try:
            import winreg

            targets = (
                ("HKCU", winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run"),
                ("HKCU", winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\RunOnce"),
                ("HKLM", winreg.HKEY_LOCAL_MACHINE, r"Software\Microsoft\Windows\CurrentVersion\Run"),
                ("HKLM", winreg.HKEY_LOCAL_MACHINE, r"Software\Microsoft\Windows\CurrentVersion\RunOnce"),
            )
            for hive_name, hive, subkey in targets:
                try:
                    with winreg.OpenKey(hive, subkey, 0, winreg.KEY_READ) as key:
                        idx = 0
                        while len(entries) < limit:
                            try:
                                name, val, _ = winreg.EnumValue(key, idx)
                            except OSError:
                                break
                            entries.append({
                                "source": f"{hive_name}\\{subkey.rsplit('\\', 1)[-1]}",
                                "name": _san(name, 48),
                                "value": _san(val, 110),
                            })
                            idx += 1
                except OSError:
                    continue
        except ImportError:
            pass

        appdata = os.environ.get("APPDATA", "")
        if appdata and len(entries) < limit:
            startup_dir = Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
            if startup_dir.is_dir():
                try:
                    for item in sorted(startup_dir.iterdir()):
                        if len(entries) >= limit:
                            break
                        entries.append({
                            "source": "StartupFolder",
                            "name": _san(item.name, 60),
                            "value": _san(str(item), 110),
                        })
                except OSError:
                    pass
    return {"count": len(entries), "entries": entries[:limit]}


def collect_listening_ports(limit: int = 16) -> dict[str, Any]:
    """Read-only snapshot of active TCP LISTEN sockets with owning process name."""
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()
    try:
        conns = psutil.net_connections(kind="tcp")
    except (psutil.AccessDenied, OSError):
        return {"count": 0, "entries": [], "note": "Access denied listing sockets"}
    for conn in conns:
        if conn.status != psutil.CONN_LISTEN or not conn.laddr:
            continue
        ip = str(conn.laddr.ip)
        port = int(conn.laddr.port)
        pid = int(conn.pid or 0)
        key = (ip, port, pid)
        if key in seen:
            continue
        seen.add(key)
        pname = "unknown"
        if pid > 0:
            try:
                pname = _san(psutil.Process(pid).name(), 40)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pname = "protected"
        rows.append({"port": port, "bind": ip, "pid": pid, "process": pname})
    rows.sort(key=lambda r: (0 if r["bind"] in ("0.0.0.0", "::") else 1, r["port"]))  # noqa: S104 - read-only display sort
    return {"count": len(rows), "entries": rows[:limit]}


def collect_network_adapters(limit: int = 8) -> dict[str, Any]:
    """Read-only network interface state, IPv4 addresses, speed, and byte counters."""
    stats = psutil.net_if_stats()
    addrs = psutil.net_if_addrs()
    io = psutil.net_io_counters(pernic=True)
    rows: list[dict[str, Any]] = []
    for name, st in stats.items():
        if not st.isup and name.lower().startswith("loopback"):
            continue
        ipv4 = next((a.address for a in addrs.get(name, []) if int(a.family) == 2), None)
        nic_io = io.get(name)
        rows.append({
            "name": _san(name, 40),
            "up": bool(st.isup),
            "speed_mbps": int(st.speed or 0),
            "ipv4": ipv4,
            "sent_mb": round(nic_io.bytes_sent / (1024 ** 2), 1) if nic_io else 0.0,
            "recv_mb": round(nic_io.bytes_recv / (1024 ** 2), 1) if nic_io else 0.0,
        })
    rows.sort(key=lambda r: (0 if r["up"] else 1, -(r["recv_mb"] + r["sent_mb"])))
    return {"count": len(rows), "adapters": rows[:limit]}


def collect_storage_volumes(limit: int = 8) -> dict[str, Any]:
    """Read-only disk volume usage summary across mounted partitions."""
    vols: list[dict[str, Any]] = []
    for part in psutil.disk_partitions(all=False):
        if "cdrom" in part.opts or not part.fstype:
            continue
        try:
            usage = psutil.disk_usage(part.mountpoint)
        except (PermissionError, OSError):
            continue
        vols.append({
            "mount": _san(part.mountpoint, 24),
            "fs": _san(part.fstype, 12),
            "total_gb": round(usage.total / (1024 ** 3), 1),
            "free_gb": round(usage.free / (1024 ** 3), 1),
            "used_pct": round(usage.percent, 1),
        })
    return {"count": len(vols), "volumes": vols[:limit]}


def collect_services() -> dict[str, Any]:
    """Read-only status of core Windows security & telemetry services."""
    if os.name != "nt" or not hasattr(psutil, "win_service_get"):
        return {"supported": False, "services": []}
    rows: list[dict[str, Any]] = []
    for svc_name in _CRITICAL_WINDOWS_SERVICES:
        try:
            svc = psutil.win_service_get(svc_name)
            info = svc.as_dict()
            rows.append({
                "name": svc_name,
                "status": str(info.get("status", "unknown")),
                "start_type": str(info.get("start_type", "unknown")),
            })
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            rows.append({"name": svc_name, "status": "unavailable", "start_type": "unknown"})
    return {"supported": True, "services": rows}


def collect_firewall_and_defender() -> dict[str, Any]:
    """Read-only summary of Aurora firewall rules and Windows Defender status."""
    out: dict[str, Any] = {"aurora_temp_blocks": [], "defender": {"available": False}}
    if os.name != "nt":
        return out
    try:
        proc = subprocess.run(
            ["netsh", "advfirewall", "firewall", "show", "rule", "name=all"],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if proc.returncode == 0:
            aurora_rules = [
                _san(line.split(":", 1)[1].strip(), 60)
                for line in proc.stdout.splitlines()
                if line.lower().startswith("rule name:") and "aurora_tempblock_" in line.lower()
            ]
            out["aurora_temp_blocks"] = aurora_rules[:12]
    except (OSError, subprocess.SubprocessError):
        pass

    try:
        ps_cmd = (
            "Get-MpComputerStatus | Select-Object "
            "AMServiceEnabled,RealTimeProtectionEnabled,AntivirusSignatureLastUpdated "
            "| ConvertTo-Json -Compress"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            import json

            parsed = json.loads(proc.stdout.strip())
            if isinstance(parsed, dict):
                out["defender"] = {
                    "available": True,
                    "am_service_enabled": parsed.get("AMServiceEnabled"),
                    "realtime_protection": parsed.get("RealTimeProtectionEnabled"),
                    "signature_updated": _san(parsed.get("AntivirusSignatureLastUpdated", ""), 40),
                }
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return out


def collect_battery_and_uptime() -> dict[str, Any]:
    """Read-only host uptime and battery/power state."""
    uptime_s = max(0, int(time.time() - psutil.boot_time()))
    hours, rem = divmod(uptime_s, 3600)
    minutes = rem // 60
    res: dict[str, Any] = {"uptime": f"{hours}h {minutes}m", "uptime_seconds": uptime_s}
    try:
        batt = psutil.sensors_battery()
        if batt is not None:
            res["battery"] = {
                "percent": round(float(batt.percent), 1),
                "plugged_in": bool(batt.power_plugged),
            }
    except (AttributeError, OSError):
        pass
    return res


def collect_health_and_audit(audit_log_path: str, *, defense_engine: Any = None) -> dict[str, Any]:
    """Read-only component health snapshot, audit hash-chain check, and drift-frozen workloads."""
    reg = get_health_registry()
    comps = {
        name: {"state": h.state, "last_error": _san(h.last_error, 80) if h.last_error else None}
        for name, h in reg.snapshot_all().items()
    }
    audit_ok, audit_count, audit_msg = AuditLog(audit_log_path).verify_chain()
    frozen: list[str] = []
    if defense_engine is not None and hasattr(defense_engine, "profiles"):
        try:
            summary = defense_engine.profiles.summary()
            frozen = [wl for wl, info in summary.items() if info.get("frozen")]
        except Exception:
            frozen = []
    return {
        "overall_health": reg.overall_state(),
        "components": comps,
        "audit_chain": {"valid": audit_ok, "entries": audit_count, "message": _san(audit_msg, 100)},
        "frozen_baselines": frozen,
    }


class SystemStatusToolkit:
    """Short-TTL cached facade executing only the requested read-only status collectors."""

    def __init__(self, *, cache_ttl_seconds: float = 20.0) -> None:
        self._ttl = cache_ttl_seconds
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def _cached(self, key: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None and (now - hit[0]) < self._ttl:
                return hit[1]
        data = fn()
        with self._lock:
            self._cache[key] = (now, data)
        return data

    def query(
        self,
        topics: list[str],
        *,
        audit_log_path: str,
        defense_engine: Any = None,
    ) -> dict[str, Any]:
        """Collect only the requested read-only status sections."""
        out: dict[str, Any] = {}
        for topic in topics:
            if topic == "startup":
                out["startup"] = self._cached("startup", collect_startup_entries)
            elif topic == "listening_ports":
                out["listening_ports"] = self._cached("listening_ports", collect_listening_ports)
            elif topic == "network_adapters":
                out["network_adapters"] = self._cached("network_adapters", collect_network_adapters)
            elif topic == "storage_volumes":
                out["storage_volumes"] = self._cached("storage_volumes", collect_storage_volumes)
            elif topic == "services":
                out["services"] = self._cached("services", collect_services)
            elif topic == "firewall_defender":
                out["firewall_defender"] = self._cached("firewall_defender", collect_firewall_and_defender)
            elif topic == "battery_uptime":
                out["battery_uptime"] = self._cached("battery_uptime", collect_battery_and_uptime)
            elif topic == "health_audit":
                out["health_audit"] = collect_health_and_audit(audit_log_path, defense_engine=defense_engine)
        return out
