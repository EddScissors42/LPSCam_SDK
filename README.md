# LPSCam SDK

Standalone Windows runtime for the **PlayStation 4 Camera (CUH-ZEY1 / CUH-ZEY2 — OV580 + Dual OV9713)**: WinUSB driver and OV580 firmware setup, a native multi-client service (`LPSCamMonitor` + `LPSCamService`), the `LPSCam.dll` C API, a 60 FPS stereo Python SDK (`lpscam_sdk`), and the **LPSCam Camera Viewer** (`LPSCamViewer.exe`).

## LPSCam Camera Viewer

The sidebar lists two **Components**:

- **Camera Preview** — live stereo video (no AI / ONNX). Resolution/FPS preset, eye selection (Right, Left or both side by side), display-only rotation and Mirror, and the front LED toggle.
- **Body Tracking** — on-demand ONNX body tracking through `LPSCamService` (skeleton, 320×240 silhouette and a top-down Depth Radar; no RGB video). It needs `LPSCamService` with `onnxruntime.dll` and `pose_landmark_full.onnx`.

The **"..."** button next to the version label slides the whole window (sidebar included) to a full-window **Settings** page, like the one in Legacy PSCam Sensor. Its **General** tab shows a **read-only** PlayStation 4 Camera status (camera state, driver package and cached firmware, plus a Refresh button), and its **About** tab shows the app name and version. The **"<"** button (or Esc) slides back to the page you were on; the camera stays open while Settings is shown. The Viewer has no driver page and cannot install, repair or remove the driver. The WinUSB driver is installed by the **LPSCam SDK Setup** wizard. To repair it, run LPSCam SDK Setup again. The uninstaller asks whether to also remove the driver from Windows.

Command-line flags of the Viewer (`main.py`): `--version`, `--preview` (default page), `--body`, `--status` (JSON hardware/driver/firmware report), and the developer flags `--install-driver`, `--uninstall-driver` and `--ensure-firmware`.

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — processes, IPC contracts (`LPV1`, `LPB1`, control pipe), Windows security model.
- [`docs/C_API.md`](docs/C_API.md) — `lpscam.h` / `LPSCam.dll` reference.
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — milestones and the Skalitz C++20 engine.

Stereo eye names follow the PS4 Camera's own labels: the **RIGHT** plane is the **geometric LEFT** camera of the pair, so disparity is `d = u_right - u_left >= 0` and `Z = f · B / d`. The values used for `f` (815 px at 1280×800) and `B` (80.4 mm) are nominal and not yet verified on hardware.

MIT License — see [`LICENSE`](LICENSE).
