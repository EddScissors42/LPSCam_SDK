"""
Unified build orchestrator for the LPSCam SDK Windows Installer (Native C++20 + PyInstaller + Inno Setup 6).

Usage:
    py packaging/build_installer.py
    py packaging/build_installer.py --skip-tests
    py packaging/build_installer.py --skip-iscc   # Build native + viewer + stage SDK + artwork only
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from version import __version__  # noqa: E402


def _load_script_fn(script_path: Path, fn_name: str):
    spec = importlib.util.spec_from_file_location(f"_lpscam_{script_path.stem}", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, fn_name)


def _run(cmd: list[str], *, cwd: Path = ROOT_DIR, env: dict[str, str] | None = None) -> None:
    print(f"[RUN] {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(cwd), env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}")


def find_iscc(explicit: str | None = None) -> Path | None:
    """Locates Inno Setup 6 compiler (`ISCC.exe`) on Windows."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    from_path = shutil.which("ISCC") or shutil.which("ISCC.exe")
    if from_path:
        candidates.append(Path(from_path))

    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        candidates.append(Path(local_app) / "Programs" / "Inno Setup 6" / "ISCC.exe")
    candidates.extend(
        [
            Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"),
            Path(r"C:\Program Files\Inno Setup 6\ISCC.exe"),
        ]
    )

    for c in candidates:
        if c.is_file():
            return c
    return None


def stage_sdk_tree(stage_dir: Path, native_dir: Path | None = None) -> None:
    """Builds a clean staging copy of the C + Python Developer SDK & examples (no __pycache__)."""
    if stage_dir.exists():
        shutil.rmtree(stage_dir)

    py_dir = stage_dir / "python"
    ex_dir = stage_dir / "examples"
    inc_dir = stage_dir / "include"
    lib_dir = stage_dir / "lib"
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store")

    shutil.copytree(ROOT_DIR / "lpscam_sdk", py_dir / "lpscam_sdk", ignore=ignore)
    (py_dir / "assets" / "driver").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        ROOT_DIR / "assets" / "driver" / "legacy_pscam_device.inf",
        py_dir / "assets" / "driver" / "legacy_pscam_device.inf",
    )
    shutil.copy2(ROOT_DIR / "pyproject.toml", py_dir / "pyproject.toml")
    shutil.copy2(ROOT_DIR / "README.md", py_dir / "README.md")
    shutil.copy2(ROOT_DIR / "LICENSE", py_dir / "LICENSE")

    inc_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT_DIR / "native" / "include" / "lpscam.h", inc_dir / "lpscam.h")

    lib_dir.mkdir(parents=True, exist_ok=True)
    if native_dir is not None and (native_dir / "LPSCam.lib").is_file():
        shutil.copy2(native_dir / "LPSCam.lib", lib_dir / "LPSCam.lib")

    shutil.copytree(ROOT_DIR / "examples", ex_dir, ignore=ignore)
    print(f"[OK] Staged Developer SDK at {stage_dir}")


def write_sha256_sums(files: list[Path], out_path: Path) -> None:
    lines: list[str] = []
    for f in files:
        if not f.is_file():
            continue
        h = hashlib.sha256()
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        lines.append(f"{h.hexdigest()}  {f.name}")
    out_path.write_text("\n".join(lines) + "\n", encoding="ascii")
    print(f"[OK] Wrote checksums to {out_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build LPSCam SDK Windows Installer (Native + PyInstaller + Inno Setup).")
    parser.add_argument("--skip-tests", action="store_true", help="Skip ruff & unittest pre-build checks")
    parser.add_argument("--skip-native", action="store_true", help="Reuse existing build/native without recompiling C++")
    parser.add_argument("--skip-onnx", action="store_true", help="Reuse existing build/onnx_runtime without fetching")
    parser.add_argument("--skip-viewer", action="store_true", help="Reuse existing dist/LPSCamViewer without rebuilding")
    parser.add_argument("--skip-iscc", action="store_true", help="Stop before invoking Inno Setup ISCC.exe")
    parser.add_argument("--iscc", default=None, help="Explicit path to ISCC.exe")
    args = parser.parse_args(argv)

    py_exe = sys.executable

    art_dir = ROOT_DIR / "build" / "installer_art"
    native_dir = ROOT_DIR / "build" / "native"
    onnx_dir = ROOT_DIR / "build" / "onnx_runtime"
    sdk_stage = ROOT_DIR / "build" / "sdk_stage"
    dist_dir = ROOT_DIR / "dist"
    viewer_dist = dist_dir / "LPSCamViewer"

    if not args.skip_onnx:
        print("[STEP] Verifying/fetching ONNX Runtime DirectML & BlazePose Full model...")
        fetch_onnx = _load_script_fn(ROOT_DIR / "packaging" / "fetch_onnx_runtime.py", "fetch_all")
        fetch_onnx(onnx_dir)

    if not args.skip_native:
        print("[STEP] Compiling native C++20 runtime (LPSCamMonitor, LPSCamService, LPSCam.dll)...")
        build_native = _load_script_fn(ROOT_DIR / "native" / "build_native.py", "build_all")
        build_native(native_dir)

    if not args.skip_tests:
        env = dict(os.environ)
        env["QT_QPA_PLATFORM"] = "offscreen"
        _run([py_exe, "-m", "ruff", "check", "."], env=env)
        _run([py_exe, "-m", "unittest", "discover", "-s", "tests", "-v"], env=env)

    print("[STEP] Generating PlayStation Blue installer artwork...")
    generate_art = _load_script_fn(ROOT_DIR / "packaging" / "generate_installer_art.py", "generate_all")
    generate_art(art_dir)

    print("[STEP] Staging C + Python Developer SDK tree...")
    stage_sdk_tree(sdk_stage, native_dir=native_dir)

    if not args.skip_viewer:
        print("[STEP] Building slim --onedir LPSCamViewer.exe with PyInstaller...")
        _run(
            [
                py_exe,
                "-m",
                "PyInstaller",
                "--clean",
                "--noconfirm",
                "--distpath",
                str(dist_dir),
                "--workpath",
                str(ROOT_DIR / "build" / "pyi"),
                str(ROOT_DIR / "packaging" / "lpscam_viewer.spec"),
            ]
        )

    viewer_exe = viewer_dist / "LPSCamViewer.exe"
    if not viewer_exe.is_file():
        raise FileNotFoundError(f"Expected built viewer at {viewer_exe}")

    if args.skip_iscc:
        print("[OK] --skip-iscc set; native runtime, viewer, SDK staging, and artwork are ready.")
        return 0

    iscc = find_iscc(args.iscc)
    if iscc is None:
        print(
            "[ERROR] Inno Setup 6 (ISCC.exe) not found. Install it with:\n"
            "  winget install --id JRSoftware.InnoSetup -e --scope user",
            file=sys.stderr,
        )
        return 2

    iss_file = ROOT_DIR / "packaging" / "installer" / "lpscam_sdk.iss"
    print(f"[STEP] Compiling Inno Setup installer using {iscc}...")
    _run(
        [
            str(iscc),
            f"/DMyAppVersion={__version__}",
            f"/DNativeDir={native_dir}",
            f"/DOnnxRuntimeDir={onnx_dir}",
            f"/DViewerDistDir={viewer_dist}",
            f"/DSdkStageDir={sdk_stage}",
            f"/DArtDir={art_dir}",
            f"/DOutputDir={dist_dir}",
            str(iss_file),
        ]
    )

    setup_exe = dist_dir / f"LPSCamSDK-Setup-v{__version__}.exe"
    if not setup_exe.is_file():
        raise FileNotFoundError(f"Expected compiled installer at {setup_exe}")

    write_sha256_sums([setup_exe], dist_dir / "SHA256SUMS.txt")
    size_mb = setup_exe.stat().st_size / (1024 * 1024)
    print(f"[DONE] Built {setup_exe} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
