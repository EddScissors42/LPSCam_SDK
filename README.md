# LPSCam SDK

Standalone Windows runtime for the **PlayStation 4 Camera (CUH-ZEY1 / CUH-ZEY2 — OV580 + Dual OV9713)**: WinUSB driver and OV580 firmware setup, a native multi-client service (`LPSCamMonitor` + `LPSCamService`), the `LPSCam.dll` C API, a 60 FPS stereo Python SDK (`lpscam_sdk`), and the **LPSCam Preview** (`LPSCamViewer.exe`).

## LPSCam Preview

The sidebar lists two **Components**:

- **Camera Preview** — live stereo video (no AI / ONNX). Resolution/FPS preset, eye selection (Right, Left or both side by side), display-only rotation and Mirror, and the front LED toggle.
- **Body Tracking** — on-demand ONNX body tracking through `LPSCamService` (skeleton, 320×240 silhouette and a top-down Depth Radar; no RGB video). Each tracked body is drawn in its slot colour, and the Distance and Energy pills show one reading per tracked slot (P1, P2, ...). By default the service halves slow limb swing in the world landmarks (x0.5 up to ~0.6 m/s, easing to x1.0 at ~2.0 m/s; a hypothesis still to be confirmed in game), so the energy readings reflect that; this also changes the slow arm/leg skeleton used for move scoring, not only energy (bones lag their measured direction during slow moves). To turn it off, put `LPSCAM_ENERGY_SCALE=1.0` in the `Environment` (REG_MULTI_SZ) value of the `LPSCamMonitor` service and restart the service; a system variable set with `setx /M` only takes effect after a reboot (see `docs/C_API.md`). It needs `LPSCamService` with `onnxruntime.dll` and `pose_landmark_full.onnx`; tracking more than one body also needs the person detector `pose_detection.onnx`.

## Multi-body tracking

`LPSCamService` tracks up to 4 bodies (`LPSCAM_MAX_BODIES`) with the same `LPSCam.dll` v2: the ABI (`LPB1` layout, structs, the 11 exports, `LPSCAM_API_VERSION = 2`, the control pipe) did not change. For now an internal limit tracks at most **2 bodies at once**, until 3–4 players are validated live. Without `pose_detection.onnx` it tracks one body in slot 0, as before, except that `body_id` now goes up on every re-acquisition (it was always 1). With the detector and one person, that person is still found by the old full-frame search; the detector only adds the second body. Multi-body tracking has been tested only with synthetic frames so far, not live with real people.

- In C, `LPSCamBodyFrame.bodies[i]` is slot `i`: untracked slots are zeroed, and bit `i` of `tracked_mask` is `bodies[i].tracked`. In Python, `read_body_frame()['bodies']` lists only the tracked bodies, each with `b['slot']` and `b['body_id']` (no `tracked` key), so index it by `b['slot']`, not by list position.
- Slots are stable: a body keeps its slot until it is lost or released as a duplicate. A body that comes back within 15 s with a matching torso signature gets its old slot back; otherwise it takes the lowest free slot.
- `body_id` is a tracking id, not a slot: it goes up by 1 on every acquisition (also on re-acquisition) and can exceed 4.
- Silhouette mask value = `slot + 1`; where bodies overlap, the nearer one wins.
- `inference_ms` is the sum of all the frame's ONNX runs: one landmark run per tracked body, the landmark runs that check new candidates (also the rejected ones), and the detector when it ran. Do not divide it by the number of bodies to get a per-body cost.
- `LPSCam_ReadBodyFrame` and `LPSCam_ReadSilhouetteMask` keep separate cursors per handle; match them by `seq`.

The **"..."** button next to the version label slides the whole window (sidebar included) to a full-window **Settings** page, like the one in Legacy PSCam Sensor. Its **General** tab shows a **read-only** PlayStation 4 Camera status (camera state, driver package and cached firmware, plus a Refresh button), and its **About** tab shows the app name and version. The **"<"** button (or Esc) slides back to the page you were on; the camera stays open while Settings is shown. The Viewer has no driver page and cannot install, repair or remove the driver. The WinUSB driver is installed by the **LPSCam SDK Setup** wizard. To repair it, run LPSCam SDK Setup again. The uninstaller asks whether to also remove the driver from Windows.

Command-line flags of the Viewer (`main.py`): `--version`, `--preview` (default page), `--body`, `--status` (JSON hardware/driver/firmware report), and the developer flags `--install-driver`, `--uninstall-driver` and `--ensure-firmware`.

## Installation and the Visual C++ runtime

`LPSCamSDK-Setup-v<version>.exe` (built by `packaging/build_installer.py` with Inno Setup 6.3 or newer: the script uses `ExecAndCaptureOutput`, and an older `ISCC.exe` stops with an `#error`) installs the driver, the service, `LPSCam.dll`, LPSCam Preview and the developer SDK. Body tracking also needs the **Microsoft Visual C++ x64 runtime** (VS 2015–2026, v14): `onnxruntime.dll` imports `MSVCP140.dll`, `MSVCP140_1.dll`, `VCRUNTIME140.dll` and `VCRUNTIME140_1.dll` from System32. `LPSCamService.exe`, `LPSCamMonitor.exe` and `LPSCam.dll` only use the UCRT that ships with Windows 10/11, and LPSCam Preview carries its own copies of these DLLs, so camera video works without the runtime.

- The setup bundles Microsoft's `VC_redist.x64.exe` (14.52.37025, pinned URL and SHA-256 in `packaging/fetch_vc_redist.py`, downloaded into `build/vc_redist/` and not committed). After it stops the old service, it runs `VC_redist.x64.exe /install /quiet /norestart`, but only if `HKLM\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64` (64- or 32-bit registry view) reports a version older than **14.44** (the toolset `onnxruntime.dll` 1.24.4 was built with) or one of the four DLLs is missing from System32. Exit codes 0, 1638 (a newer version is already installed) and 3010 (restart required; the finish page then asks for a restart) count as success. Any other exit code stops the setup on the "Preparing to Install" page with the code and the manual download link (`https://aka.ms/vc14/vc_redist.x64.exe`); a silent setup then exits with code 7. Nothing has been copied at that point, so on an upgrade the setup first registers the existing `LPSCamMonitor` service again (`--install-service`), and the old install keeps working, camera video included. The uninstaller leaves the runtime in place because it is shared.
- After copying the files, the setup runs `LPSCamService.exe --check-runtime`, which loads `onnxruntime.dll` the way body tracking does. If that fails, the setup shows the reason (suppressed with `/SUPPRESSMSGBOXES`). Run that command yourself to check a PC: it prints one `OK: ...` or `ERROR: ...` line and exits with 0, or with 2 (`onnxruntime.dll` not found), 3 (it could not be loaded) or 4 (`OrtApi` v17 missing).
- At run time, the service refuses to load `onnxruntime.dll` when the runtime is older than 14.40, because that version crashes inside `std::mutex`. It judges this on the file version of `System32\msvcp140.dll`, the file that actually loads, and uses the registered version only if that file version cannot be read. After a `VC_redist.x64.exe` exit 3010 with the restart declined, the registry already shows the new version while the old DLL stays in System32 until the reboot; the service then refuses with a clean `ERROR` line that says to restart Windows, instead of crashing. `--check-runtime` prints both versions. Between 14.40 and 14.44 it loads the DLL and logs a warning. When the DLL does not load, it writes an `[LPSCamBody] ERROR: ...` line naming the Visual C++ runtime to `%ProgramData%\LegacySensor\Logs\lpscam_service.log`, and `LPSCam_EnableBodyTracking(1)` returns `LPSCAM_ERR_UNSUPPORTED` as before (no ABI change).

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — processes, IPC contracts (`LPV1`, `LPB1`, control pipe), Windows security model.
- [`docs/C_API.md`](docs/C_API.md) — `lpscam.h` / `LPSCam.dll` reference.
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — milestones, the Skalitz C++20 engine and multi-body tracking (Marco 3.1).

Stereo eye names follow the PS4 Camera's own labels: the **RIGHT** plane is the **geometric LEFT** camera of the pair, so disparity is `d = u_right - u_left >= 0` and `Z = f · B / d`. The values used for `f` (815 px at 1280×800) and `B` (80.4 mm) are nominal and not yet verified on hardware.

MIT License — see [`LICENSE`](LICENSE).
