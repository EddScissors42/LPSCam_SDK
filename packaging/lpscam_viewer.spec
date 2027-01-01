# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller --onedir specification for LPSCam Preview (`LPSCamViewer.exe`).
Packaged into `C:\\Program Files\\LPSCam SDK\\Viewer\\` by the Inno Setup installer
for instant (<1s) startup without %TEMP% re-extraction.
"""
from pathlib import Path
import sys

from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo,
    StringFileInfo,
    StringStruct,
    StringTable,
    VarFileInfo,
    VarStruct,
    VSVersionInfo,
)

BASE_DIR = Path(SPECPATH).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from version import APP_NAME, VERSION_STRING, __version__

_ver_parts = [int(p) if p.isdigit() else 0 for p in (__version__.split(".") + ["0", "0", "0"])[:4]]
_ver_tuple = (_ver_parts[0], _ver_parts[1], _ver_parts[2], _ver_parts[3])

pe_version_info = VSVersionInfo(
    ffi=FixedFileInfo(
        filevers=_ver_tuple,
        prodvers=_ver_tuple,
        mask=0x3F,
        flags=0x0,
        OS=0x40004,
        fileType=0x1,
        subtype=0x0,
        date=(0, 0),
    ),
    kids=[
        StringFileInfo(
            [
                StringTable(
                    "040904B0",
                    [
                        StringStruct("CompanyName", "LegacyPSCam"),
                        StringStruct("FileDescription", "LPSCam Preview"),
                        StringStruct("FileVersion", f"{__version__}.0"),
                        StringStruct("InternalName", "LPSCamViewer"),
                        StringStruct("LegalCopyright", "MIT License — LegacyPSCam Contributors"),
                        StringStruct("OriginalFilename", "LPSCamViewer.exe"),
                        StringStruct("ProductName", APP_NAME),
                        StringStruct("ProductVersion", VERSION_STRING),
                    ],
                )
            ]
        ),
        VarFileInfo([VarStruct("Translation", [1033, 1200])]),
    ],
)

block_cipher = None

added_datas = [
    (str(BASE_DIR / "assets"), "assets"),
]

a = Analysis(
    [str(BASE_DIR / "main.py")],
    pathex=[str(BASE_DIR)],
    binaries=[],
    datas=added_datas,
    hiddenimports=[
        "PySide6.QtCore",
        "PySide6.QtGui",
        "PySide6.QtWidgets",
        "PySide6.QtSvg",
        "lpscam_sdk",
        "lpscam_sdk.constants",
        "lpscam_sdk.diag",
        "lpscam_sdk.diagnostics",
        "lpscam_sdk.driver_installer",
        "lpscam_sdk.firmware_manager",
        "lpscam_sdk.frame_streamer",
        "lpscam_sdk.platform_utils",
        "lpscam_sdk.service_client",
        "lpscam_sdk.usb_device",
        "lpscam_sdk.usb_speed",
        "lpscam_sdk.winusb_bindings",
        "ui",
        "ui.icons",
        "ui.main_window",
        "ui.body_inspector",
        "ui.kinect_look",
        "ui.orbit_view",
        "ui.room_view",
        "ui.stereo_view",
        "ui.styles",
        "ui.theme",
        "ui.widgets",
        "ui.pages",
        "ui.pages.body_page",
        "ui.pages.diagnostics_page",
        "ui.pages.no_camera_page",
        "ui.pages.preview_page",
        "ui.pages.room_page",
        "ui.pages.settings_page",
        "ui.driver_status",
        "assets",
        "version",
        "PIL",
        "PIL.Image",
        "PIL.ImageDraw",
        "PIL.ImageFont",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "matplotlib",
        "scipy",
        "unittest",
        "pytest",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtPdf",
        "PySide6.QtPdfWidgets",
        "PySide6.QtNetwork",
        "PySide6.QtOpenGL",
        "PySide6.QtOpenGLWidgets",
        "PySide6.QtSql",
        "PySide6.QtTest",
        "PySide6.QtWebEngine",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtMultimedia",
        "PySide6.QtMultimediaWidgets",
        "PySide6.Qt3DCore",
        "PySide6.QtCharts",
        "PIL.AvifImagePlugin",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# Surgical pruning of unused heavy DLLs/plugins to keep LPSCamSDK-Setup.exe slim
_PRUNE_SUBSTRINGS = (
    "opencv_videoio_ffmpeg",
    "opengl32sw.dll",
    "qt6quick",
    "qt6qml",
    "qt6pdf",
    "qt6opengl",
    "qt6network",
    "qtnetwork.pyd",
    "qt6webengine",
    "qt6multimedia",
    "qt6charts",
    "qdirect2d.dll",
    "qtiff.dll",
    "qwebp.dll",
    "pil/_avif",
    "pil\\_avif",
    "__pycache__",
    ".pyc",
)


def _should_keep(entry) -> bool:
    dest = str(entry[0]).replace("\\", "/").lower()
    src = str(entry[1]).replace("\\", "/").lower() if len(entry) > 1 else ""
    return not any(tok in dest or tok in src for tok in _PRUNE_SUBSTRINGS)


a.binaries = [b for b in a.binaries if _should_keep(b)]
a.datas = [d for d in a.datas if _should_keep(d)]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)
_icon_file = BASE_DIR / "assets" / "icons" / "app_icon.ico"
icon_path = str(_icon_file) if _icon_file.exists() else None

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="LPSCamViewer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=True,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    version=pe_version_info,
    icon=icon_path,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="LPSCamViewer",
)
