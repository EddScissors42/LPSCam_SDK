#!/usr/bin/env python3
"""
Fetches and SHA-256 verifies the official Microsoft Visual C++ v14 x64 Redistributable
(VS 2015-2026 runtime: MSVCP140.dll, MSVCP140_1.dll, VCRUNTIME140.dll, VCRUNTIME140_1.dll).

Why: `onnxruntime.dll` (ONNX Runtime 1.24.4, linked with MSVC 14.44) imports MSVCP140.dll,
MSVCP140_1.dll, VCRUNTIME140.dll and VCRUNTIME140_1.dll from the system. Our own binaries
(LPSCamService.exe, LPSCamMonitor.exe, PSCamera10.dll) only import the in-box UCRT
(api-ms-win-crt-*), and the PyInstaller Viewer carries its own app-local copies, so the
redistributable is needed only for body tracking.

Output (ignored by Git; bundled by Inno Setup and run only when needed):
  build/vc_redist/VC_redist.x64.exe

Usage:
  py packaging/fetch_vc_redist.py
  py packaging/fetch_vc_redist.py --force
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
import urllib.request

ROOT_DIR = Path(__file__).resolve().parent.parent

# Pinned, immutable Microsoft download (the aka.ms/vc14/vc_redist.x64.exe link moves with every
# update, so it is not used for the build). The SHA-256 is also part of Microsoft's URL path.
VC_REDIST_VERSION = "14.52.37025.0"
VC_REDIST_URL = (
    "https://download.visualstudio.microsoft.com/download/pr/c5d455ba-0384-409f-a5c4-c8faba4b0205/"
    "7ACA0477C32519E54D888102ECF02495C8C05F83D61858A73BF75958DDC29835/VC_redist.x64.exe"
)
VC_REDIST_SHA256 = "7aca0477c32519e54d888102ecf02495c8c05f83d61858a73bf75958ddc29835"
VC_REDIST_SIZE = 18_863_152
VC_REDIST_FILENAME = "VC_redist.x64.exe"

# Minimum installed runtime (HKLM\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64 Major/Minor/Bld)
# below which the installer runs the bundled redistributable. onnxruntime.dll 1.24.4 was linked
# with MSVC 14.44, and a runtime older than the build toolset is not supported by Microsoft.
VC_RUNTIME_MIN_MAJOR = 14
VC_RUNTIME_MIN_MINOR = 44
VC_RUNTIME_MIN_BLD = 0

# Exit codes of VC_redist.x64.exe /install /quiet /norestart that count as success.
VC_REDIST_OK_EXIT_CODES = (0, 1638, 3010)  # 1638 = newer version present, 3010 = reboot required


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _download(url: str, timeout_s: float = 120.0) -> bytes:
    print(f"[GET] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "LPSCamSDK-Build/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} for {url}")
        return resp.read()


def fetch_vc_redist(out_dir: Path, force: bool = False) -> Path:
    """Returns the verified `VC_redist.x64.exe` path, downloading it if missing or mismatched."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / VC_REDIST_FILENAME
    if not force and dest.is_file() and _sha256_file(dest) == VC_REDIST_SHA256:
        print(f"[OK] {dest.name} {VC_REDIST_VERSION} already present (sha256 verified)")
        return dest

    data = _download(VC_REDIST_URL)
    got_sha = hashlib.sha256(data).hexdigest().lower()
    if len(data) != VC_REDIST_SIZE or got_sha != VC_REDIST_SHA256:
        raise RuntimeError(
            f"{VC_REDIST_FILENAME} verification failed: size={len(data)} (expected {VC_REDIST_SIZE}) "
            f"sha256={got_sha} (expected {VC_REDIST_SHA256})"
        )
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    print(f"[OK] {dest.name} {VC_REDIST_VERSION} ({len(data) / (1024 * 1024):.2f} MB) sha256={got_sha}")
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch the Microsoft Visual C++ x64 Redistributable.")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "build" / "vc_redist")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    fetch_vc_redist(args.out_dir, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
