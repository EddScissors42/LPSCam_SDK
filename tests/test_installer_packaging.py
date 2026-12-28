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
            "LPSCam.dll",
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
            builder_mod.stage_sdk_tree(stage)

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


if __name__ == "__main__":
    unittest.main()
