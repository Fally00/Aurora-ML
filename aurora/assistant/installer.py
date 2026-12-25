"""Pinned, SHA-256-verified installer for Aurora's local GPU-only LLM runtime & GGUF."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from config import LLM_DIR

LOGGER = logging.getLogger(__name__)

# Custom fine-tuned Aurora-4B GGUF hosted on Hugging Face (~2.33 GB weights, ~2.6-2.7 GB VRAM on RTX 5050).
AURORA_4B_MODEL_NAME = "Aurora-4B-Defender-Q4_K_M.gguf"
DEFAULT_MODEL_NAME = AURORA_4B_MODEL_NAME
DEFAULT_MODEL_URL = (
    "https://huggingface.co/Fally00/Aurora-4B-Defender-GGUF/resolve/main/"
    "Aurora-4B-Defender-Q4_K_M.gguf"
)
DEFAULT_MODEL_SHA256 = "40407f1f8334f55018120056639d91edc38fd5468c32c65fe9bcb0d34510bce3"
DEFAULT_SERVER_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b13661/"
    "llama-b13661-bin-win-vulkan-x64.zip"
)
# Pinned SHA-256 of extracted llama-server.exe from llama.cpp b13661 win-vulkan-x64.
DEFAULT_SERVER_SHA256 = "f63c49cdf80d14944653ad94c4b763248334dbc70bf2e0fcadfb7482d6105a86"
DEFAULT_SERVER_BINARY = "llama-server.exe"


class LLMIntegrityError(RuntimeError):
    """Raised when the local LLM binary or GGUF fails SHA-256 verification."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class LLMInstallStatus:
    """Snapshot of the local LLM directory and SHA-256 verification state."""

    installed: bool
    verified: bool
    llm_dir: str
    binary_path: Optional[str] = None
    model_path: Optional[str] = None
    model_name: Optional[str] = None
    model_size_mb: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "installed": self.installed,
            "verified": self.verified,
            "llm_dir": self.llm_dir,
            "binary_path": self.binary_path,
            "model_path": self.model_path,
            "model_name": self.model_name,
            "model_size_mb": round(self.model_size_mb, 1),
            "error": self.error,
        }


def _download_file(url: str, dest: Path, *, progress: Optional[Callable[[str], None]] = None) -> None:
    if not url.startswith("https://"):
        raise ValueError(f"Refusing non-HTTPS download URL: {url!r}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".download")
    if progress:
        progress(f"Downloading {dest.name}...")
    req = urllib.request.Request(url, headers={"User-Agent": "Aurora-ML/2.0"})  # noqa: S310 - HTTPS enforced above
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:  # noqa: S310 - HTTPS enforced above
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    os.replace(tmp, dest)


class LLMInstaller:
    """Installs, SHA-256-verifies, and removes Aurora's external GPU LLM runtime."""

    def __init__(self, llm_dir: str | Path = LLM_DIR) -> None:
        self.llm_dir = Path(llm_dir)
        self.manifest_path = self.llm_dir / "manifest.json"

    def status(self, *, verify_hashes: bool = True) -> LLMInstallStatus:
        if not self.manifest_path.exists():
            return LLMInstallStatus(
                installed=False,
                verified=False,
                llm_dir=str(self.llm_dir),
                error="Not installed (run: aurora llm install)",
            )
        try:
            manifest = self.verify() if verify_hashes else self._check_manifest_files()
            model_rel = str(manifest["model_file"])
            bin_rel = str(manifest["binary_file"])
            model_path = self.llm_dir / model_rel
            bin_path = self.llm_dir / bin_rel
            size_mb = model_path.stat().st_size / (1024 ** 2) if model_path.exists() else 0.0
            return LLMInstallStatus(
                installed=True,
                verified=verify_hashes,
                llm_dir=str(self.llm_dir),
                binary_path=str(bin_path),
                model_path=str(model_path),
                model_name=model_path.name,
                model_size_mb=size_mb,
                error=None if verify_hashes else "Verifying SHA-256 integrity...",
            )
        except (LLMIntegrityError, OSError, ValueError, KeyError) as exc:
            return LLMInstallStatus(
                installed=True,
                verified=False,
                llm_dir=str(self.llm_dir),
                error=str(exc),
            )

    def _check_manifest_files(self) -> dict[str, Any]:
        """Fast metadata check (manifest structure + path containment + file existence, <1 ms)."""
        if not self.manifest_path.exists():
            raise LLMIntegrityError(f"Missing LLM manifest at {self.manifest_path}")
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise LLMIntegrityError(f"Corrupted LLM manifest: {exc}") from exc

        files_sha = manifest.get("files_sha256")
        if not isinstance(files_sha, dict) or not files_sha:
            raise LLMIntegrityError("LLM manifest missing files_sha256")

        llm_root = str(self.llm_dir.resolve())
        for rel_name in files_sha:
            target = (self.llm_dir / str(rel_name)).resolve()
            if not str(target).startswith(llm_root):
                raise LLMIntegrityError(f"Path traversal rejected in manifest: {rel_name!r}")
            if not target.exists():
                raise LLMIntegrityError(f"Missing LLM artifact: {rel_name}")
        return manifest

    def verify(self) -> dict[str, Any]:
        """Verify SHA-256 digests of the binary and GGUF model against manifest.json."""
        manifest = self._check_manifest_files()
        files_sha = manifest["files_sha256"]

        for rel_name, expected in files_sha.items():
            target = (self.llm_dir / str(rel_name)).resolve()
            actual = _sha256_file(target)
            if actual.lower() != str(expected).lower():
                raise LLMIntegrityError(
                    f"SHA-256 mismatch for {rel_name}: expected {str(expected)[:12]}..., got {actual[:12]}..."
                )
        return manifest

    def install(
        self,
        *,
        server_source: str = DEFAULT_SERVER_URL,
        model_source: str = DEFAULT_MODEL_URL,
        model_filename: str = DEFAULT_MODEL_NAME,
        expected_server_sha256: Optional[str] = None,
        expected_model_sha256: Optional[str] = None,
        progress: Optional[Callable[[str], None]] = None,
    ) -> dict[str, Any]:
        """Install llama-server.exe and a GGUF model from local paths or HTTPS URLs with SHA-256 pins."""
        self.llm_dir.mkdir(parents=True, exist_ok=True)
        bin_dest = self.llm_dir / DEFAULT_SERVER_BINARY
        model_dest = self.llm_dir / Path(model_filename).name
        if expected_model_sha256 is None and model_source == DEFAULT_MODEL_URL:
            expected_model_sha256 = DEFAULT_MODEL_SHA256
        if expected_server_sha256 is None and server_source == DEFAULT_SERVER_URL:
            expected_server_sha256 = DEFAULT_SERVER_SHA256

        # Stage server binary + DLLs in a temporary directory first so an untrusted or
        # tampered zip/binary can NEVER overwrite an existing verified runtime in llm_dir.
        staging_dir = self.llm_dir / ".staging_install"
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        staging_dir.mkdir(parents=True, exist_ok=True)
        staged_bin = staging_dir / DEFAULT_SERVER_BINARY
        try:
            # 1. Acquire llama-server.exe (direct file, local zip, or HTTPS zip/exe)
            if server_source.startswith("https://"):
                if server_source.lower().endswith(".zip"):
                    zip_tmp = staging_dir / "llama-server-bundle.zip"
                    _download_file(server_source, zip_tmp, progress=progress)
                    self._extract_server_zip(zip_tmp, dest_dir=staging_dir)
                    zip_tmp.unlink(missing_ok=True)
                else:
                    _download_file(server_source, staged_bin, progress=progress)
            else:
                src_path = Path(server_source)
                if not src_path.exists():
                    raise FileNotFoundError(f"Server source not found: {src_path}")
                if src_path.suffix.lower() == ".zip":
                    self._extract_server_zip(src_path, dest_dir=staging_dir)
                else:
                    shutil.copy2(src_path, staged_bin)
                    for dll in src_path.parent.glob("*.dll"):
                        shutil.copy2(dll, staging_dir / dll.name)

            if not staged_bin.exists():
                raise FileNotFoundError(f"{DEFAULT_SERVER_BINARY} not found after extraction")

            server_sha = _sha256_file(staged_bin)
            if expected_server_sha256 and server_sha.lower() != expected_server_sha256.lower():
                raise LLMIntegrityError(
                    f"llama-server.exe SHA-256 mismatch: expected {expected_server_sha256}, got {server_sha}"
                )

            # Promote verified server binary & DLLs into llm_dir.
            shutil.copy2(staged_bin, bin_dest)
            for dll in sorted(staging_dir.glob("*.dll")):
                shutil.copy2(dll, self.llm_dir / dll.name)
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)

        # 2. Acquire GGUF model (verify into temp file before replacing model_dest)
        model_tmp = self.llm_dir / (model_dest.name + ".tmp")
        try:
            if model_source.startswith("https://"):
                _download_file(model_source, model_tmp, progress=progress)
            else:
                src_model = Path(model_source)
                if not src_model.exists():
                    raise FileNotFoundError(f"Model source not found: {src_model}")
                shutil.copy2(src_model, model_tmp)

            model_sha = _sha256_file(model_tmp)
            if expected_model_sha256 and model_sha.lower() != expected_model_sha256.lower():
                raise LLMIntegrityError(
                    f"{model_dest.name} SHA-256 mismatch: expected {expected_model_sha256}, got {model_sha}"
                )
            os.replace(model_tmp, model_dest)
        finally:
            model_tmp.unlink(missing_ok=True)

        files_sha = {
            bin_dest.name: server_sha,
            model_dest.name: model_sha,
        }
        for dll in sorted(self.llm_dir.glob("*.dll")):
            files_sha[dll.name] = _sha256_file(dll)

        manifest = {
            "installed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "binary_file": bin_dest.name,
            "model_file": model_dest.name,
            "server_source": server_source,
            "model_source": model_source,
            "files_sha256": files_sha,
        }
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.manifest_path)
        return manifest

    def _extract_server_zip(self, zip_path: Path, *, dest_dir: Optional[Path] = None) -> None:
        target_dir = dest_dir or self.llm_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                name = Path(member.filename).name
                if name.lower() == DEFAULT_SERVER_BINARY or name.lower().endswith(".dll"):
                    dest = target_dir / name
                    with zf.open(member) as src, dest.open("wb") as out:
                        shutil.copyfileobj(src, out)

    def uninstall(self) -> bool:
        if not self.llm_dir.exists():
            return False
        shutil.rmtree(self.llm_dir)
        return True
