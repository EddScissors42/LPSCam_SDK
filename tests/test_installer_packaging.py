"""
Packaging & Windows Installer validation tests for LPSCam SDK:
- PowerShell AST syntax validation for install_driver.ps1 & uninstall_driver.ps1
- Constant parity between Python SDK (constants.py / driver_installer.py) and PowerShell installer scripts
- PlayStation Blue multi-DPI BMP artwork generation
- Inno Setup script (lpscam_sdk.iss) component/type/path integrity
- SDK staging layout and LPSCAM_SDK_DIR INF resolution
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestInstallerPackaging(unittest.TestCase):
    def test_powershell_driver_scripts_syntax_and_constant_parity(self):
        from lpscam_sdk.constants import FIRMWARE_DOWNLOAD_URLS, FIRMWARE_SHA256, FIRMWARE_SIZE
        from lpscam_sdk.driver_installer import OWN_INF_FILENAME, PS4DriverInstaller

        install_ps1 = ROOT_DIR / "packaging" / "installer" / "install_driver.ps1"
        uninstall_ps1 = ROOT_DIR / "packaging" / "installer" / "uninstall_driver.ps1"
        self.assertTrue(install_ps1.is_file())
        self.assertTrue(uninstall_ps1.is_file())

        install_txt = install_ps1.read_text(encoding="utf-8")
        uninstall_txt = uninstall_ps1.read_text(encoding="utf-8")

        # Exact constant parity with Python SDK
        self.assertIn(str(FIRMWARE_SIZE), install_txt)
        self.assertIn(FIRMWARE_SHA256, install_txt)
        self.assertIn(PS4DriverInstaller.LOCAL_CERT_SUBJECT, install_txt)
        self.assertIn(OWN_INF_FILENAME, install_txt)
        for url in FIRMWARE_DOWNLOAD_URLS:
            self.assertIn(url, install_txt)

        self.assertIn(PS4DriverInstaller.LOCAL_CERT_SUBJECT, uninstall_txt)
        self.assertIn(OWN_INF_FILENAME, uninstall_txt)

        # Native Windows PowerShell AST parser check (0 syntax errors)
        if os.name == "nt":
            for script in (install_ps1, uninstall_ps1):
                cmd = [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    (
                        "$errs = $null; $toks = $null; "
                        f"[System.Management.Automation.Language.Parser]::ParseFile('{script}', [ref]$toks, [ref]$errs) | Out-Null; "
                        "if ($errs.Count -gt 0) { $errs | ForEach-Object { Write-Error $_.Message }; exit 1 }"
                    ),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"PowerShell syntax error in {script.name}: {proc.stderr or proc.stdout}",
                )

    def test_generate_installer_art_outputs_valid_bmps(self):
        art_mod = _load_module_from_path("_test_art", ROOT_DIR / "packaging" / "generate_installer_art.py")
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            files = art_mod.generate_all(out_dir)
            self.assertEqual(len(files), 6)

            for dpi, expected_size in art_mod.SIDEBAR_SIZES.items():
                p = out_dir / f"wizard_sidebar_{dpi}.bmp"
                self.assertTrue(p.is_file())
                with Image.open(p) as img:
                    self.assertEqual(img.format, "BMP")
                    self.assertEqual(img.mode, "RGB")
                    self.assertEqual(img.size, expected_size)

            for dpi, expected_size in art_mod.SMALL_SIZES.items():
                p = out_dir / f"wizard_small_{dpi}.bmp"
                self.assertTrue(p.is_file())
                with Image.open(p) as img:
                    self.assertEqual(img.format, "BMP")
                    self.assertEqual(img.mode, "RGB")
                    self.assertEqual(img.size, expected_size)

    def test_inno_setup_script_integrity(self):
        iss_path = ROOT_DIR / "packaging" / "installer" / "lpscam_sdk.iss"
        self.assertTrue(iss_path.is_file())
        text = iss_path.read_text(encoding="utf-8")

        # Direct all-in-one English-only installer: no component selection & no language dialog
        self.assertNotIn("[Types]", text)
        self.assertNotIn("[Components]", text)
        self.assertNotIn("brazilianportuguese", text.lower())

        for required in (
            "ShowLanguageDialog=no",
            'Name: "english"',
            "legacy_pscam_device.inf",
            "install_driver.ps1",
            "uninstall_driver.ps1",
            "LPSCamMonitor.exe",
            "LPSCamService.exe",
            "PSCam.dll",
            "onnxruntime.dll",
            "DirectML.dll",
            "pose_landmark_full.onnx",
            "pose_detection.onnx",
            "NOTICE_models.txt",
            'DestDir: "{sys}"',
            "--install-service",
            "--uninstall-service",
            "LPSCAM_SDK_DIR",
            "LPSCamViewer.exe",
            "--preview",
            "runasoriginaluser",
            "PrivilegesRequired=admin",
            "WizardStyle=modern",
        ):
            self.assertIn(required, text, f"Missing expected entry in lpscam_sdk.iss: {required}")

        # The client DLL is PSCam.dll: the files with its old names are only ever deleted on upgrade
        files = text[text.index("[Files]"):text.index("[InstallDelete]")]
        for old in ("LPSCam.dll", "PSCamera10"):
            self.assertNotIn(old, files)
        self.assertIn('Source: "{#NativeDir}\\PSCam.dll"; DestDir: "{sys}"', files)
        self.assertIn('Source: "{#NativeDir}\\PSCam.dll"; DestDir: "{app}\\Runtime"', files)
        deletes = text[text.index("[InstallDelete]"):text.index("[Icons]")]
        for name in ("LPSCam", "PSCamera10"):
            for old in (f"{{sys}}\\{name}.dll", f"{{app}}\\Runtime\\{name}.dll", f"{{app}}\\SDK\\lib\\{name}.lib"):
                self.assertIn(f'Type: files; Name: "{old}"', deletes)

        # Zero references to external games (e.g. Legacy Lab) in UI or installer files
        for folder in (ROOT_DIR / "ui", ROOT_DIR / "packaging" / "installer"):
            for path in folder.rglob("*"):
                if path.is_file() and path.suffix.lower() in (".py", ".iss", ".ps1"):
                    content = path.read_text(encoding="utf-8", errors="ignore").lower()
                    self.assertNotIn("legacy lab", content, f"Unexpected 'Legacy Lab' mention in {path}")
                    self.assertNotIn("legacylab", content, f"Unexpected 'LegacyLab' mention in {path}")

    def test_sdk_staging_and_env_inf_resolution(self):
        from lpscam_sdk.driver_installer import OWN_INF_FILENAME, PS4DriverInstaller

        builder_mod = _load_module_from_path("_test_builder", ROOT_DIR / "packaging" / "build_installer.py")
        with tempfile.TemporaryDirectory() as td:
            stage = Path(td) / "sdk_stage"
            fake_native = Path(td) / "native"
            fake_native.mkdir()
            (fake_native / "PSCam.lib").write_bytes(b"!<arch>\n")
            builder_mod.stage_sdk_tree(stage, native_dir=fake_native)
            self.assertTrue((stage / "lib" / "PSCam.lib").is_file())
            (fake_native / "PSCam.lib").unlink()   # never an installer without the .lib, as happened silently before
            with self.assertRaises(FileNotFoundError):
                builder_mod.stage_sdk_tree(Path(td) / "no_lib", native_dir=fake_native)

            self.assertTrue((stage / "python" / "lpscam_sdk" / "__init__.py").is_file())
            self.assertTrue((stage / "python" / "assets" / "driver" / OWN_INF_FILENAME).is_file())
            self.assertTrue((stage / "python" / "pyproject.toml").is_file())
            self.assertTrue((stage / "include" / "lpscam.h").is_file())
            self.assertTrue((stage / "examples" / "check_status.py").is_file())
            self.assertTrue((stage / "examples" / "preview_opencv.py").is_file())
            self.assertTrue((stage / "examples" / "body_tracking_preview.py").is_file())
            self.assertTrue((stage / "examples" / "c_preview.c").is_file())
            self.assertEqual(list(stage.rglob("__pycache__")), [])

            # Installed layout LPSCAM_SDK_DIR -> <InstallDir>\driver\legacy_pscam_device.inf
            fake_install = Path(td) / "ProgramFiles_LPSCamSDK"
            (fake_install / "driver").mkdir(parents=True)
            fake_inf = fake_install / "driver" / OWN_INF_FILENAME
            fake_inf.write_text("[Version]\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"LPSCAM_SDK_DIR": str(fake_install)}):
                self.assertEqual(PS4DriverInstaller.get_inf_path(), fake_inf)


class TestVcRedistPackaging(unittest.TestCase):
    """Microsoft Visual C++ x64 Redistributable needed by onnxruntime.dll (body tracking)."""

    VC_DLLS = {"msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll"}

    @classmethod
    def setUpClass(cls):
        cls.vc = _load_module_from_path("_test_vc_redist", ROOT_DIR / "packaging" / "fetch_vc_redist.py")
        cls.iss = (ROOT_DIR / "packaging" / "installer" / "lpscam_sdk.iss").read_text(encoding="utf-8")

    def test_pinned_download_constants(self):
        vc = self.vc
        self.assertTrue(vc.VC_REDIST_URL.startswith("https://download.visualstudio.microsoft.com/"))
        self.assertNotIn("aka.ms", vc.VC_REDIST_URL)  # moving link: not reproducible
        self.assertIn(vc.VC_REDIST_SHA256.upper(), vc.VC_REDIST_URL)
        self.assertRegex(vc.VC_REDIST_SHA256, r"^[0-9a-f]{64}$")
        self.assertEqual(vc.VC_REDIST_FILENAME, "VC_redist.x64.exe")
        self.assertEqual(tuple(vc.VC_REDIST_OK_EXIT_CODES), (0, 1638, 3010))
        self.assertGreater(vc.VC_REDIST_SIZE, 10_000_000)
        ver = tuple(int(x) for x in vc.VC_REDIST_VERSION.split("."))
        minimum = (vc.VC_RUNTIME_MIN_MAJOR, vc.VC_RUNTIME_MIN_MINOR, vc.VC_RUNTIME_MIN_BLD)
        self.assertGreaterEqual(ver[:3], minimum, "Bundled redistributable is older than the required runtime")

    def test_fetch_verifies_size_and_sha256(self):
        vc = self.vc
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            with mock.patch.object(vc, "_download", return_value=b"not the redistributable"):
                with self.assertRaises(RuntimeError):
                    vc.fetch_vc_redist(out)
            self.assertFalse((out / vc.VC_REDIST_FILENAME).exists())

            import hashlib

            blob = b"MZ" + b"\x00" * 1022
            with mock.patch.multiple(
                vc, VC_REDIST_SHA256=hashlib.sha256(blob).hexdigest(), VC_REDIST_SIZE=len(blob)
            ):
                with mock.patch.object(vc, "_download", return_value=blob) as dl:
                    path = vc.fetch_vc_redist(out)
                    self.assertEqual(path.read_bytes(), blob)
                    vc.fetch_vc_redist(out)  # verified copy present: no second download
                    self.assertEqual(dl.call_count, 1)

    def test_inno_script_runs_redist_only_when_needed(self):
        vc, text = self.vc, self.iss
        for required in (
            'Source: "{#VcRedistDir}\\VC_redist.x64.exe"; Flags: dontcopy',
            "ExtractTemporaryFile('VC_redist.x64.exe')",
            "'/install /quiet /norestart'",
            "SOFTWARE\\Microsoft\\VisualStudio\\14.0\\VC\\Runtimes\\x64",
            "HKLM64",
            "HKLM32",
            "0, 1638:",
            "3010: VCRedistNeedsRestart := True;",
            "function NeedRestart(): Boolean;",
            "Result := InstallVCRedistIfNeeded();",
            "'--check-runtime'",
            f'#define VcRedistVersion "{vc.VC_REDIST_VERSION}"',
            f"#define VcRuntimeMinMajor {vc.VC_RUNTIME_MIN_MAJOR}",
            f"#define VcRuntimeMinMinor {vc.VC_RUNTIME_MIN_MINOR}",
            f"#define VcRuntimeMinBld {vc.VC_RUNTIME_MIN_BLD}",
        ):
            self.assertIn(required, text, f"Missing expected entry in lpscam_sdk.iss: {required}")
        for dll in self.VC_DLLS:
            self.assertIn(f"{{sys}}\\{dll}", text)
        # The redistributable runs after the old service is stopped (it may hold the runtime loaded).
        prep = text[text.index("function PrepareToInstall"):]
        prep = prep[: prep.index("function InitializeUninstall")]
        self.assertLess(prep.index("'--stop-service'"), prep.index("InstallVCRedistIfNeeded()"))
        # An update stops the service, it never deletes it: the Environment value (its settings) would go too.
        self.assertNotIn("--uninstall-service", prep)
        # ...and whatever ends Setup before the new files are in place starts the service again.
        deinit = text[text.index("procedure DeinitializeSetup"):]
        self.assertIn("'start LPSCamMonitor'", deinit[: deinit.index("\nend;")])

    def test_setup_reports_what_could_not_be_installed(self):
        """[Run] ignores exit codes: the driver and the service are installed from [Code], which checks them."""
        text = self.iss
        run = text[text.index("[Run]"): text.index("[Code]")]
        self.assertNotIn("install_driver.ps1", run)
        self.assertNotIn("LPSCamMonitor.exe", run)
        step = text[text.index("function InstallDriverAndService"): text.index("function CheckBodyTracking")]
        for required in ("install_driver.ps1", "ResultCode = 2", "'--install-service'", "ServiceStopped := False"):
            self.assertIn(required, step)
        ps1 = (ROOT_DIR / "packaging" / "installer" / "install_driver.ps1").read_text(encoding="utf-8-sig")
        self.assertIn("if (-not $script:FirmwareReady) { exit 2 }", ps1)
        self.assertEqual(ps1.count("-DeleteKey"), 2)    # the signing key never stays on the PC

    def test_inno_script_needs_the_inno_version_it_uses(self):
        text = self.iss
        # ExecAndCaptureOutput / TExecOutput need Inno Setup 6.3+: older ISCC stops with a clear #error.
        self.assertIn("#if Ver < EncodeVer(6,3,0)", text)
        self.assertLess(text.index("#if Ver < EncodeVer(6,3,0)"), text.index("ExecAndCaptureOutput(ServiceExe"))
        # Inno parses any [Code] line starting with '[' as a section tag.
        code = text[text.index("[Code]") + len("[Code]"):]
        for line in code.splitlines():
            self.assertFalse(line.lstrip().startswith("["), f"Line parsed as a section tag: {line!r}")

    def test_build_installer_passes_vc_defines(self):
        vc = self.vc
        builder = _load_module_from_path("_test_builder_vc", ROOT_DIR / "packaging" / "build_installer.py")
        defines = builder.iscc_vc_redist_defines(vc, Path("X:/vc"))
        self.assertIn(f"/DVcRedistDir={Path('X:/vc')}", defines)
        self.assertIn(f"/DVcRedistVersion={vc.VC_REDIST_VERSION}", defines)
        self.assertIn(f"/DVcRuntimeMinMinor={vc.VC_RUNTIME_MIN_MINOR}", defines)

    def test_service_minimum_matches_installer(self):
        import re

        src = (ROOT_DIR / "native" / "tracking" / "onnx_backend.hpp").read_text(encoding="utf-8")
        m = re.search(r"kVcRuntimeRecommendedMinor\s*=\s*(\d+)", src)
        self.assertIsNotNone(m)
        self.assertEqual(int(m.group(1)), self.vc.VC_RUNTIME_MIN_MINOR)
        self.assertIn("ERROR_MOD_NOT_FOUND", src)
        # The refuse-below-14.40 guard reads the file version of the msvcp140.dll that loads (a 3010
        # redist leaves the registry new and the System32 file old until the reboot).
        load = src[src.index("static HMODULE load_ort_library"):]
        load = load[: load.index("LoadLibraryExW(ort_path")]
        self.assertIn("effective_vc_runtime_version(", load)
        self.assertIn("GetFileVersionInfoW", src)

    def test_pe_imports_need_only_the_redistributable_dlls(self):
        try:
            import pefile
        except ImportError:
            self.skipTest("pefile not installed")
        ort = ROOT_DIR / "build" / "onnx_runtime" / "onnxruntime.dll"
        if not ort.is_file():
            self.skipTest("build/onnx_runtime not fetched")

        def vc_imports(path: Path) -> set[str]:
            pe = pefile.PE(str(path), fast_load=True)
            pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
            names = {e.dll.decode().lower() for e in getattr(pe, "DIRECTORY_ENTRY_IMPORT", [])}
            pe.close()
            return {n for n in names if n.startswith(("msvcp", "vcruntime", "concrt", "vcomp"))}

        # An ORT bump that needs another VC DLL (msvcp140_2, concrt140, ...) must update the installer check.
        self.assertTrue(vc_imports(ort) <= self.VC_DLLS, vc_imports(ort))
        native_dir = ROOT_DIR / "build" / "native"
        for name in ("LPSCamService.exe", "LPSCamMonitor.exe", "PSCam.dll"):
            if (native_dir / name).is_file():
                self.assertEqual(vc_imports(native_dir / name), set(), f"{name} must only need the in-box UCRT")

    def test_service_check_runtime_cli(self):
        exe = ROOT_DIR / "build" / "native" / "LPSCamService.exe"
        if os.name != "nt" or not exe.is_file():
            self.skipTest("native service not built")
        env = {k: v for k, v in os.environ.items() if k not in ("LPSCAM_ORT_DLL", "LPSCAM_SDK_DIR")}
        proc = subprocess.run([str(exe), "--check-runtime"], capture_output=True, text=True, timeout=60, env=env)
        line = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else ""
        if proc.returncode == 0:
            self.assertTrue(line.startswith("OK: onnxruntime "), line)
        else:
            self.assertIn(proc.returncode, (2, 3, 4), line)
            self.assertTrue(line.startswith("ERROR: "), line)
        if (ROOT_DIR / "build" / "onnx_runtime" / "onnxruntime.dll").is_file():
            import winreg

            try:
                with winreg.OpenKey(
                    winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64"
                ) as key:
                    minor = int(winreg.QueryValueEx(key, "Minor")[0])
            except OSError:
                minor = -1
            if minor >= self.vc.VC_RUNTIME_MIN_MINOR:
                self.assertEqual(proc.returncode, 0, line)


if __name__ == "__main__":
    unittest.main()
