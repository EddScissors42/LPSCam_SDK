"""
LPSCam SDK Example — Live 60 FPS PlayStation 4 Camera preview using OpenCV.

Reads through LPSCamService, so games and other apps can use the camera at the same time. Only on a PC without the
service does it open the camera directly, and then no other program can use it meanwhile.

Run directly from `%LPSCAM_SDK_DIR%\\SDK\\examples\\` or the repository root:
    py preview_opencv.py

Keys:
    1 / 2 / 3  — Switch lens: Right / Left / Stereo Side-by-Side
    L          — Toggle front camera LED
    Q / ESC    — Quit
"""
from __future__ import annotations

from pathlib import Path
import sys

import cv2

_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE.parent / "python", _HERE.parent):
    if (_candidate / "lpscam_sdk").is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from lpscam_sdk import EYE_BOTH_SBS, EYE_LEFT, EYE_RIGHT, create_camera_backend  # noqa: E402


def main() -> int:
    cam = create_camera_backend(target_w=1280, target_h=800, target_fps=60, eye=EYE_RIGHT)
    if not cam.start():
        print(f"[ERROR] {cam.last_error}")
        print("Check the USB 3.0 connection and the driver, and that no other program holds the camera.")
        return 1

    print(f"[OK] Streaming {cam.actual_width}x{cam.actual_height} @ {cam.actual_fps} FPS. Press Q or ESC to quit.")
    led_on = True
    try:
        while True:
            frame = cam.read_frame(only_new=False)
            if frame is not None:
                cv2.imshow("LPSCam SDK — PS4 Camera Preview (Q to quit)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord("1"):
                cam.set_eye(EYE_RIGHT)
            elif key == ord("2"):
                cam.set_eye(EYE_LEFT)
            elif key == ord("3"):
                cam.set_eye(EYE_BOTH_SBS)
            elif key in (ord("l"), ord("L")):
                led_on = not led_on
                cam.usb_dev.set_led(led_on)
    finally:
        cam.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
