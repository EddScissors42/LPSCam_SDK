#!/usr/bin/env python3
"""
Unified Native Runtime Compiler & PE Verifier for LPSCam SDK (via `ziglang`).

Compiles 64-bit Windows C++20 zero-dependency binaries:
  - LPSCamMonitor.exe  (Windows Service SCM supervisor + PnP auto-firmware)
  - LPSCamService.exe  (Multi-client OV580 8-URB WinUSB frame broker)
  - LPSCam.dll         (Public C API client library, installed to Runtime/ & System32/)
  - LPSCam.lib         (Import library for C/C++ developers)

Usage:
  py native/build_native.py                 # Build into build/native/
  py native/build_native.py --check         # Build into temp dir & verify PE32+ exports
  py native/build_native.py --out-dir PATH  # Custom output directory
"""
from __future__ import annotations

import argparse
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

NATIVE_DIR = Path(__file__).resolve().parent
ROOT_DIR = NATIVE_DIR.parent

REQUIRED_DLL_EXPORTS = (
    "LPSCam_GetApiVersion",
    "LPSCam_GetStatus",
    "LPSCam_Open",
    "LPSCam_Close",
    "LPSCam_ReadStereoYuy2",
    "LPSCam_ReadColorBgr",
    "LPSCam_SetLed",
    "LPSCam_SetVideoMode",
    "LPSCam_EnableBodyTracking",
    "LPSCam_ReadBodyFrame",
    "LPSCam_ReadSilhouetteMask",
)


def inspect_pe_exports(pe_path: Path) -> tuple[int, list[str]]:
    """Parses PE optional header magic (0x020B PE32+) and export table names."""
    data = pe_path.read_bytes()
    if len(data) < 64 or data[:2] != b"MZ":
        raise ValueError(f"{pe_path.name}: missing MZ header")
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe_off : pe_off + 4] != b"PE\x00\x00":
        raise ValueError(f"{pe_path.name}: missing PE signature")
    nsec = struct.unpack_from("<H", data, pe_off + 6)[0]
    opt_size = struct.unpack_from("<H", data, pe_off + 20)[0]
    opt_off = pe_off + 24
    magic = struct.unpack_from("<H", data, opt_off)[0]
    sec_off = opt_off + opt_size

    sections = []
    for i in range(nsec):
        s = sec_off + i * 40
        vsize, vaddr, rsize, rptr = struct.unpack_from("<IIII", data, s + 8)
        sections.append((vaddr, max(vsize, rsize), rptr))

    def rva_to_off(rva: int) -> int | None:
        for va, vs, rp in sections:
            if va <= rva < va + vs:
                return rp + (rva - va)
        return None

    def read_cstr(off: int | None) -> str:
        if off is None or off >= len(data):
            return ""
        end = data.find(b"\x00", off)
        return data[off:end].decode("ascii", errors="ignore")

    dd_off = opt_off + (112 if magic == 0x20B else 96)
    exp_rva, exp_sz = struct.unpack_from("<II", data, dd_off)
    if exp_rva == 0 or exp_sz == 0:
        return magic, []
    eoff = rva_to_off(exp_rva)
    if eoff is None:
        return magic, []

    n_names = struct.unpack_from("<I", data, eoff + 24)[0]
    names_rva = struct.unpack_from("<I", data, eoff + 32)[0]
    noff = rva_to_off(names_rva)
    if noff is None:
        return magic, []

    names = [
        read_cstr(rva_to_off(struct.unpack_from("<I", data, noff + i * 4)[0]))
        for i in range(n_names)
    ]
    return magic, names


def _run_zig(args: list[str]) -> None:
    cmd = [sys.executable, "-m", "ziglang", *args]
    print(f"[ZIG] {' '.join(args[:8])} ...")
    proc = subprocess.run(cmd, cwd=str(ROOT_DIR), capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout, file=sys.stderr)
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"ziglang failed (rc={proc.returncode})")


def build_all(out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    common_flags = [
        "-target", "x86_64-windows-gnu",
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-municode",
        "-static-libgcc",
        "-static-libstdc++",
        f"-I{NATIVE_DIR / 'include'}",
        f"-I{NATIVE_DIR / 'common'}",
        "-isystem", str(NATIVE_DIR / "third_party" / "onnxruntime"),
    ]

    # 1. LPSCamService.exe
    svc_exe = out_dir / "LPSCamService.exe"
    _run_zig([
        "c++",
        *common_flags,
        str(NATIVE_DIR / "service" / "main.cpp"),
        "-o", str(svc_exe),
        "-ladvapi32",
    ])

    # 2. LPSCamMonitor.exe
    mon_exe = out_dir / "LPSCamMonitor.exe"
    _run_zig([
        "c++",
        *common_flags,
        str(NATIVE_DIR / "monitor" / "main.cpp"),
        "-o", str(mon_exe),
        "-ladvapi32",
    ])

    # 3. LPSCam.dll + LPSCam.lib (import library)
    dll_path = out_dir / "LPSCam.dll"
    lib_path = out_dir / "LPSCam.lib"
    _run_zig([
        "c++",
        "-target", "x86_64-windows-gnu",
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-shared",
        "-static-libgcc",
        "-static-libstdc++",
        f"-I{NATIVE_DIR / 'include'}",
        f"-I{NATIVE_DIR / 'common'}",
        str(NATIVE_DIR / "sdk_dll" / "lpscam_dll.cpp"),
        str(NATIVE_DIR / "sdk_dll" / "lpscam.def"),
        "-o", str(dll_path),
        f"-Wl,--out-implib,{lib_path}",
        "-ladvapi32",
    ])

    # Verify PE32+ headers and exact DLL export table
    for exe in (svc_exe, mon_exe):
        magic, _ = inspect_pe_exports(exe)
        if magic != 0x020B:
            raise ValueError(f"{exe.name}: expected PE32+ (0x020B), got {hex(magic)}")

    dll_magic, exports = inspect_pe_exports(dll_path)
    if dll_magic != 0x020B:
        raise ValueError(f"{dll_path.name}: expected PE32+ (0x020B), got {hex(dll_magic)}")
    missing = [e for e in REQUIRED_DLL_EXPORTS if e not in exports]
    if missing:
        raise ValueError(f"{dll_path.name}: missing exports {missing} (found: {exports})")

    print(
        f"[OK] Built native runtime in {out_dir}:\n"
        f"     LPSCamMonitor.exe ({mon_exe.stat().st_size / 1024:.1f} KB)\n"
        f"     LPSCamService.exe ({svc_exe.stat().st_size / 1024:.1f} KB)\n"
        f"     LPSCam.dll        ({dll_path.stat().st_size / 1024:.1f} KB, {len(exports)} exports)\n"
        f"     LPSCam.lib        ({lib_path.stat().st_size / 1024:.1f} KB)"
    )
    return {
        "monitor": mon_exe,
        "service": svc_exe,
        "dll": dll_path,
        "lib": lib_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compile LPSCam native C++20 runtime via ziglang.")
    parser.add_argument("--check", action="store_true", help="Build into a temporary directory to verify compilation")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "build" / "native", help="Output directory")
    args = parser.parse_args(argv)

    if args.check:
        with tempfile.TemporaryDirectory(prefix="lpscam_native_check_") as td:
            build_all(Path(td))
        return 0

    build_all(args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
