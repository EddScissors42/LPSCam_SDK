"""
LPSCam SDK Example — Live On-Demand ONNX Runtime Body Tracking & Silhouette Preview.

Connects to `LPSCamService` via `PSCamera10.dll`, enables on-demand BlazePose Full
inference (DirectML GPU or CPU), and renders the 33-landmark skeleton + 320x240
silhouette mask on top of the live 60 FPS PlayStation 4 Camera video.

LPSCamService tracks up to 4 bodies (LPSCAM_MAX_BODIES). Each body has a stable slot,
and the mask value of a body is slot + 1, so one colour per slot paints both its
skeleton and its silhouette. body_id is a separate, monotonic tracking id.

Run directly from `%LPSCAM_SDK_DIR%\\SDK\\examples\\` or the repository root:
    py body_tracking_preview.py
"""
from __future__ import annotations

from pathlib import Path
import sys
import time

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE.parent / "python", _HERE.parent):
    if (_candidate / "lpscam_sdk").is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from lpscam_sdk import EYE_RIGHT, LPSCamServiceBackend  # noqa: E402

BONES = (
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (0, 11), (0, 12),
)

# One colour per slot in BGR: slot 0 (mask value 1) .. slot 3 (mask value 4).
SLOT_COLORS_BGR = (
    (255, 206, 86),   # P1 blue
    (96, 188, 255),   # P2 orange
    (150, 245, 115),  # P3 green
    (245, 150, 255),  # P4 magenta
)


def main() -> int:
    cam = LPSCamServiceBackend(target_w=1280, target_h=800, target_fps=60, eye=EYE_RIGHT)
    if not cam.start():
        print(f"[ERROR] {cam.last_error}")
        return 1

    if not cam.enable_body_tracking(True):
        print(f"[ERROR] {cam.last_error} (onnxruntime.dll / pose_landmark_full.onnx missing?)")
        cam.stop()
        return 2

    print("[OK] Body tracking active! Press Q or ESC to quit.")
    body = mask = None
    body_t = mask_t = 0.0
    try:
        while True:
            frame = cam.read_frame(only_new=False)
            # Bodies come 30 times a second, pictures 60: only the picture waits (each only_new=False read waits for new
            # data, up to 50 ms), and the last skeleton stays on screen until the next one, 0.3 s at most.
            now = time.monotonic()
            new_body, new_mask = cam.read_body_frame(only_new=True), cam.read_silhouette_mask(only_new=True)
            if new_body is not None or now - body_t > 0.3:
                body, body_t = new_body, now
            if new_mask is not None or now - mask_t > 0.3:
                mask, mask_t = new_mask, now
            if frame is None:
                if (cv2.waitKey(5) & 0xFF) in (ord("q"), ord("Q"), 27):
                    break
                continue

            vis = frame.copy()
            h, w = vis.shape[:2]

            if mask is not None and np.any(mask > 0):
                m_up = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                tint = np.zeros_like(vis)
                for slot, color in enumerate(SLOT_COLORS_BGR):
                    tint[m_up == slot + 1] = color
                vis = np.where((m_up > 0)[:, :, None], cv2.addWeighted(vis, 0.75, tint, 0.25, 0), vis)

            if body is not None:
                for b in body["bodies"]:
                    lm = b["landmarks"]
                    color = SLOT_COLORS_BGR[int(b["slot"]) % len(SLOT_COLORS_BGR)]
                    for a, c in BONES:
                        if lm[a, 3] > 0.35 and lm[c, 3] > 0.35:
                            p1 = (int(lm[a, 0] * w), int(lm[a, 1] * h))
                            p2 = (int(lm[c, 0] * w), int(lm[c, 1] * h))
                            cv2.line(vis, p1, p2, color, 3, cv2.LINE_AA)
                    for i in range(lm.shape[0]):
                        if lm[i, 3] > 0.35:
                            cv2.circle(vis, (int(lm[i, 0] * w), int(lm[i, 1] * h)), 4, (255, 255, 255), -1)
                    if lm[0, 3] > 0.35:
                        label = f"P{int(b['slot']) + 1} id {b['body_id']}"
                        org = (int(lm[0, 0] * w) - 30, max(16, int(lm[0, 1] * h) - 24))
                        cv2.putText(vis, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

                hud = f"{body['provider']} | {body['inference_ms']:.1f} ms | Bodies: {len(body['bodies'])}"
                cv2.putText(vis, hud, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow("LPSCam SDK — Body Tracking (Q to quit)", vis)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q"), 27):
                break
    finally:
        cam.enable_body_tracking(False)
        cam.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
