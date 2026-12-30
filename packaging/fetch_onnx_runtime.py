#!/usr/bin/env python3
"""
Fetches and SHA-256 verifies the official Microsoft ONNX Runtime (DirectML + CPU)
win-x64 binaries and the Apache-2.0 BlazePose Full ONNX model for LPSCam SDK.

Outputs into `build/onnx_runtime/` (ignored by Git; bundled by Inno Setup):
  - onnxruntime.dll            (Microsoft.ML.OnnxRuntime.DirectML — MIT License)
  - DirectML.dll               (Microsoft.AI.DirectML — MIT License)
  - LICENSE_onnxruntime.txt
  - models/pose_landmark_full.onnx  (BlazePose Full 33-landmark + segmentation mask — Apache-2.0)
  - models/pose_detection.onnx      (BlazePose person detector, SSD 224x224 — Apache-2.0)

Usage:
  py packaging/fetch_onnx_runtime.py
  py packaging/fetch_onnx_runtime.py --extract-headers native/third_party/onnxruntime
"""
from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
import shutil
import sys
import urllib.request
import zipfile

ROOT_DIR = Path(__file__).resolve().parent.parent

ORT_VERSION = "1.24.4"
ORT_NUGET_URL = (
    f"https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/"
    f"{ORT_VERSION}/microsoft.ml.onnxruntime.directml.{ORT_VERSION}.nupkg"
)

DML_VERSION = "1.15.4"
DML_NUGET_URL = (
    f"https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/"
    f"{DML_VERSION}/microsoft.ai.directml.{DML_VERSION}.nupkg"
)

POSE_MODEL_URLS = (
    "https://huggingface.co/unity/inference-engine-blaze-pose/resolve/main/models/pose_landmarks_detector_full.onnx",
)

DETECTOR_MODEL_URLS = (
    "https://huggingface.co/unity/inference-engine-blaze-pose/resolve/main/models/pose_detection.onnx",
)
DETECTOR_MODEL_SIZE = 15_058_101

EXPECTED_SHA256: dict[str, str] = {
    "onnxruntime.dll": "e7eedec6a6f26dc39dc948276a75ef6d2bee3fff944d874ceed0bbd3b97bff40",
    "DirectML.dll": "9c9e6d822561c6c41b90e6994b3e8857cf1d66dbfb1e0c4c799c7c89b4e92da1",
    "pose_landmark_full.onnx": "ae17ee8f076a5bbc28f65b939f46139c10f10c51ec4392a011e56d06d3f76c5d",
    "pose_detection.onnx": "72081da8481170bc6d8fafa716455ee210b61a8cefed84c67fcbbf889a4c38cf",
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().lower()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _download(url: str, timeout_s: float = 60.0) -> bytes:
    print(f"[GET] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "LPSCamSDK-Build/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} for {url}")
        return resp.read()


def _extract_member(zf: zipfile.ZipFile, suffix_lower: str, dest: Path) -> bool:
    for name in zf.namelist():
        norm = name.replace("\\", "/").lower()
        if norm.endswith(suffix_lower):
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(name))
            return True
    return False


def _is_expected(path: Path) -> bool:
    """The file is there and is the pinned one (an interrupted write or an older version is fetched again)."""
    return path.is_file() and _sha256_file(path) == EXPECTED_SHA256[path.name]


def fetch_all(out_dir: Path, extract_headers_dir: Path | None = None, force: bool = False) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ort_dll = out_dir / "onnxruntime.dll"
    dml_dll = out_dir / "DirectML.dll"
    ort_lic = out_dir / "LICENSE_onnxruntime.txt"
    model_path = out_dir / "models" / "pose_landmark_full.onnx"
    detector_path = out_dir / "models" / "pose_detection.onnx"

    need_ort = force or not _is_expected(ort_dll) or not ort_lic.is_file() or (extract_headers_dir is not None)
    if need_ort:
        raw = _download(ORT_NUGET_URL)
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            if not _extract_member(zf, "runtimes/win-x64/native/onnxruntime.dll", ort_dll):
                raise RuntimeError("onnxruntime.dll not found inside NuGet package")
            # The package names it LICENSE; it has to ship with the DLL
            if not any(_extract_member(zf, name, ort_lic) for name in ("license.txt", "license")):
                raise RuntimeError("ONNX Runtime license not found inside NuGet package")
            if extract_headers_dir is not None:
                extract_headers_dir.mkdir(parents=True, exist_ok=True)
                for member in zf.namelist():
                    norm = member.replace("\\", "/").lower()
                    if norm.startswith("build/native/include/") and norm.endswith("_c_api.h"):
                        fname = Path(member).name
                        (extract_headers_dir / fname).write_bytes(zf.read(member))
                shutil.copy2(ort_lic, extract_headers_dir / "LICENSE_onnxruntime.txt")
        got_sha = _sha256_file(ort_dll)
        expected = EXPECTED_SHA256.get("onnxruntime.dll", "")
        if expected and got_sha != expected:
            ort_dll.unlink(missing_ok=True)
            raise RuntimeError(f"onnxruntime.dll SHA-256 mismatch: {got_sha} != {expected}")
        print(f"[OK] {ort_dll.name} ({ort_dll.stat().st_size / (1024*1024):.2f} MB) sha256={got_sha}")

    if force or not _is_expected(dml_dll):
        raw = _download(DML_NUGET_URL)
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            if not _extract_member(zf, "bin/x64-win/directml.dll", dml_dll):
                raise RuntimeError("DirectML.dll not found inside NuGet package")
        got_sha = _sha256_file(dml_dll)
        expected = EXPECTED_SHA256.get("DirectML.dll", "")
        if expected and got_sha != expected:
            dml_dll.unlink(missing_ok=True)
            raise RuntimeError(f"DirectML.dll SHA-256 mismatch: {got_sha} != {expected}")
        print(f"[OK] {dml_dll.name} ({dml_dll.stat().st_size / (1024*1024):.2f} MB) sha256={got_sha}")

    if force or not _is_expected(model_path):
        model_data = None
        last_err: Exception | None = None
        for url in POSE_MODEL_URLS:
            try:
                blob = _download(url, timeout_s=90.0)
                if len(blob) >= 5_000_000:
                    model_data = blob
                    break
            except Exception as exc:
                last_err = exc
                print(f"[WARN] Failed {url}: {exc}")
        if model_data is None:
            raise RuntimeError(f"Could not download BlazePose Full ONNX model: {last_err}")
        expected = EXPECTED_SHA256.get("pose_landmark_full.onnx", "")
        got_sha = _sha256_bytes(model_data)
        if expected and got_sha != expected:
            raise RuntimeError(f"pose_landmark_full.onnx SHA-256 mismatch: {got_sha} != {expected}")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_path.write_bytes(model_data)
        print(f"[OK] {model_path.name} ({len(model_data) / (1024*1024):.2f} MB) sha256={got_sha}")

    detector_expected = EXPECTED_SHA256["pose_detection.onnx"]
    if force or not detector_path.is_file() or _sha256_file(detector_path) != detector_expected:
        detector_data = None
        last_err = None
        for url in DETECTOR_MODEL_URLS:
            try:
                blob = _download(url, timeout_s=90.0)
                if len(blob) == DETECTOR_MODEL_SIZE:
                    detector_data = blob
                    break
                print(f"[WARN] {url}: unexpected size {len(blob)} (expected {DETECTOR_MODEL_SIZE})")
            except Exception as exc:
                last_err = exc
                print(f"[WARN] Failed {url}: {exc}")
        if detector_data is None:
            raise RuntimeError(f"Could not download BlazePose person detector ONNX model: {last_err}")
        got_sha = _sha256_bytes(detector_data)
        if got_sha != detector_expected:
            raise RuntimeError(f"pose_detection.onnx SHA-256 mismatch: {got_sha} != {detector_expected}")
        detector_path.parent.mkdir(parents=True, exist_ok=True)
        detector_path.write_bytes(detector_data)
        print(f"[OK] {detector_path.name} ({len(detector_data) / (1024*1024):.2f} MB) sha256={got_sha}")

    return {
        "onnxruntime_dll": ort_dll,
        "directml_dll": dml_dll,
        "model": model_path,
        "detector_model": detector_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch ONNX Runtime DirectML + BlazePose Full ONNX model.")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "build" / "onnx_runtime")
    parser.add_argument("--extract-headers", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    fetch_all(args.out_dir, extract_headers_dir=args.extract_headers, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
