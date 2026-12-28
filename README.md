# LPSCam SDK

Standalone Windows **WinUSB driver manager**, **OV580 firmware utility**, and **60 FPS stereo Python SDK** for the **PlayStation 4 Camera (CUH-ZEY1 / CUH-ZEY2 — OV580 + Dual OV9713)**.

Built as a focused, zero-bloatware sibling of [Legacy PSCam Sensor](https://github.com/EddScissors42/LegacyPSCam_Sensor), delivering:

1. **Driver & Firmware Manager (Qt 6 UI + CLI):**
   - 1-click local PKI catalog signing + `pnputil` installation, repair, and clean uninstall of `assets/driver/legacy_pscam_device.inf` (`WinUSB.sys` bound to `VID_05A9&PID_0580`, `PID_058A`, and `PID_058B&MI_00` with `DeviceInterfaceGUIDs` + `WinusbIsochUsed = 1`).
   - Automatic download, SHA-1 / SHA-256 verification, and caching of the 68,032-byte OV580 `firmware.bin` at `%ProgramData%\LegacySensor\Firmware\firmware.bin` — **100% compatible with Legacy Lab's native PS4 Camera mode and Legacy PSCam Sensor**.
   - Direct bootloader (`05A9:0580`) firmware upload and live PnP/WinUSB hardware status monitoring.
2. **Embedded 60 FPS Live Camera Preview:**
   - Direct 8-URB asynchronous WinUSB isochronous video preview embedded inside the PlayStation-themed Qt 6 window (Light & Dark Mode).
   - Live controls for Resolution/FPS (`1280x800 @ 60/30 FPS`, `640x400 @ 120/60/30 FPS`), Camera Eye (`Right`, `Left`, `Stereo SBS`), Orientation (`0°/90°/180°/270°`), Mirror, and front camera LED (`0x2706`).
3. **Pure UI-Free Python SDK (`lpscam_sdk/`):**
   - Zero `PySide6`, `MediaPipe`, or game-hook dependencies inside `lpscam_sdk/`.

---

## Quick Start

```powershell
pip install -r requirements.txt
python main.py
```

### CLI Commands

```powershell
python main.py --version          # Print SDK version
python main.py --status           # Inspect USB PnP, WinUSB driver, and OV580 firmware status as JSON
python main.py --ensure-firmware  # Download & SHA-256 verify firmware.bin into %ProgramData%\LegacySensor\Firmware\
python main.py --install-driver   # Install/repair the WinUSB driver package (UAC prompt)
```

### Python SDK Example

```python
from lpscam_sdk import PS4CameraBackend, PS4DriverInstaller, PS4UsbDevice

print(PS4UsbDevice.probe_hardware_status())
print(PS4DriverInstaller.get_driver_install_info())

cam = PS4CameraBackend(target_w=1280, target_h=800, target_fps=60, eye="right")
if cam.start():
    try:
        frame_bgr = cam.read_frame(only_new=False)
        # Or grab synchronized stereo eyes:
        stereo = cam.read_stereo_frames(only_new=False)
    finally:
        cam.stop()
```

---

## Running Tests

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
python -m ruff check .
python -m unittest discover -s tests -v
```

## License

MIT License — see [`LICENSE`](LICENSE).
