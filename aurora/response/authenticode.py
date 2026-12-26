"""Cached Windows Authenticode signature verification via WinVerifyTrust (ctypes).

Prevents Aurora's AUTO mode from blindly suspending or quarantining validly signed
Microsoft or vendor binaries without explicit human review.
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading
from dataclasses import dataclass
from typing import Optional

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SignatureInfo:
    """Result of checking a file's Authenticode signature."""

    signed_valid: bool
    status: str  # "valid" | "unsigned" | "invalid" | "unavailable" | "unsupported"
    win_status_code: Optional[int] = None


_CACHE_LOCK = threading.Lock()
_SIG_CACHE: dict[tuple[str, int, int], SignatureInfo] = {}
_MAX_CACHE_ENTRIES = 512


def _win_verify_trust(path: str) -> SignatureInfo:
    """Verify Authenticode signature locally using winstock WinVerifyTrust (no network revocation lag)."""
    try:
        from ctypes import wintypes

        class _GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", wintypes.DWORD),
                ("Data2", wintypes.WORD),
                ("Data3", wintypes.WORD),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        class _WINTRUST_FILE_INFO(ctypes.Structure):
            _fields_ = [
                ("cbStruct", wintypes.DWORD),
                ("pcwszFilePath", wintypes.LPCWSTR),
                ("hFile", wintypes.HANDLE),
                ("pgKnownSubject", ctypes.c_void_p),
            ]

        class _WINTRUST_DATA(ctypes.Structure):
            _fields_ = [
                ("cbStruct", wintypes.DWORD),
                ("pPolicyCallbackData", ctypes.c_void_p),
                ("pSIPClientData", ctypes.c_void_p),
                ("dwUIChoice", wintypes.DWORD),
                ("fdwRevocationChecks", wintypes.DWORD),
                ("dwUnionChoice", wintypes.DWORD),
                ("pFile", ctypes.POINTER(_WINTRUST_FILE_INFO)),
                ("dwStateAction", wintypes.DWORD),
                ("hWVTStateData", wintypes.HANDLE),
                ("pwszURLReference", wintypes.LPCWSTR),
                ("dwProvFlags", wintypes.DWORD),
                ("dwUIContext", wintypes.DWORD),
                ("pSignatureSettings", ctypes.c_void_p),
            ]

        # WINTRUST_ACTION_GENERIC_VERIFY_V2 = {00AAC56B-CD44-11D0-8CC2-00C04FC295EE}
        action_guid = _GUID(
            0x00AAC56B,
            0xCD44,
            0x11D0,
            (ctypes.c_ubyte * 8)(0x8C, 0xC2, 0x00, 0xC0, 0x4F, 0xC2, 0x95, 0xEE),
        )
        file_info = _WINTRUST_FILE_INFO()
        file_info.cbStruct = ctypes.sizeof(_WINTRUST_FILE_INFO)
        file_info.pcwszFilePath = path
        file_info.hFile = None
        file_info.pgKnownSubject = None

        wt_data = _WINTRUST_DATA()
        wt_data.cbStruct = ctypes.sizeof(_WINTRUST_DATA)
        wt_data.dwUIChoice = 2  # WTD_UI_NONE
        wt_data.fdwRevocationChecks = 0  # WTD_REVOKE_NONE (fast offline check)
        wt_data.dwUnionChoice = 1  # WTD_CHOICE_FILE
        wt_data.pFile = ctypes.pointer(file_info)
        wt_data.dwStateAction = 1  # WTD_STATEACTION_VERIFY
        wt_data.dwProvFlags = 0x00001000  # WTD_CACHE_ONLY_URL_RETRIEVAL (never stall on network)

        wintrust = ctypes.windll.wintrust
        status = int(wintrust.WinVerifyTrust(None, ctypes.byref(action_guid), ctypes.byref(wt_data)))

        # Close WinVerifyTrust state handle cleanly to avoid leaks.
        wt_data.dwStateAction = 2  # WTD_STATEACTION_CLOSE
        wintrust.WinVerifyTrust(None, ctypes.byref(action_guid), ctypes.byref(wt_data))

        if status == 0:
            return SignatureInfo(signed_valid=True, status="valid", win_status_code=0)
        # TRUST_E_NOSIGNATURE = 0x800B0100 (-2146762496)
        if (status & 0xFFFFFFFF) == 0x800B0100:
            return SignatureInfo(signed_valid=False, status="unsigned", win_status_code=status)
        return SignatureInfo(signed_valid=False, status="invalid", win_status_code=status)
    except Exception as exc:
        LOGGER.debug("WinVerifyTrust failed for %s: %s", path, exc)
        return SignatureInfo(signed_valid=False, status="unavailable")


def verify_authenticode(path: str | os.PathLike[str] | None) -> SignatureInfo:
    """Return cached Authenticode verification result for ``path``."""
    if not path:
        return SignatureInfo(signed_valid=False, status="unavailable")
    if os.name != "nt":
        return SignatureInfo(signed_valid=False, status="unsupported")
    target = str(path).strip()
    if not target:
        return SignatureInfo(signed_valid=False, status="unavailable")
    try:
        st = os.stat(target)
    except OSError:
        return SignatureInfo(signed_valid=False, status="unavailable")

    key = (os.path.normcase(os.path.abspath(target)), st.st_size, st.st_mtime_ns)
    with _CACHE_LOCK:
        hit = _SIG_CACHE.get(key)
        if hit is not None:
            return hit

    info = _win_verify_trust(target)
    with _CACHE_LOCK:
        if len(_SIG_CACHE) >= _MAX_CACHE_ENTRIES:
            _SIG_CACHE.clear()
        _SIG_CACHE[key] = info
    return info
