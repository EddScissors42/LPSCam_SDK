"""
BlazePose person detector tests (`native/tracking/pose_detector_math.hpp` + `pose_detector.hpp`).

1. SSD anchors from `skalitz_parity_cli --test-ssd-anchors` vs an independent Python port of MediaPipe's
   SsdAnchorsCalculator (pose_detection options) and fixed golden values.
2. Decode + weighted NMS + letterbox removal + ROI from `--feed-detector-decode` on handcrafted raw outputs vs a
   Python reference.
3. When build/onnx_runtime has onnxruntime.dll and models/pose_detection.onnx: compiles
   `native/tools/pose_detector_probe.cpp` and checks the real model I/O through the ORT C API and that an empty
   frame yields no person. The probe only loads ORT + the model (no camera, no service, no shared memory) and runs
   with an isolated LPSCAM_IPC_NAMESPACE so its log never reaches ProgramData.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_skalitz_parity import _build_parity_cli, _run_cli  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent
ONNX_DIR = ROOT_DIR / "build" / "onnx_runtime"
PROBE_SRC = ROOT_DIR / "native" / "tools" / "pose_detector_probe.cpp"

INPUT = 224
NUM_ANCHORS = 2254


def _py_anchors() -> list[tuple[float, float, float, float]]:
    """Independent port of MediaPipe SsdAnchorsCalculator with the pose_detection options."""
    num_layers = 5
    strides = [8, 16, 32, 32, 32]
    min_scale, max_scale = 0.1484375, 0.75

    def scale(i: int) -> float:
        return min_scale + (max_scale - min_scale) * i / (num_layers - 1)

    anchors = []
    layer = 0
    while layer < num_layers:
        per_cell = 0
        last = layer
        while last < num_layers and strides[last] == strides[layer]:
            _ = scale(last)
            per_cell += 2  # aspect_ratios [1.0] + interpolated_scale_aspect_ratio 1.0
            last += 1
        fm = math.ceil(INPUT / strides[layer])
        for y in range(fm):
            for x in range(fm):
                for _a in range(per_cell):
                    anchors.append(((x + 0.5) / fm, (y + 0.5) / fm, 1.0, 1.0))  # fixed_anchor_size
        layer = last
    return anchors


def _sigmoid(x: float) -> float:
    x = max(-100.0, min(100.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def _py_decode(raw: dict[int, tuple[float, list[float]]], anchors, min_score: float) -> list[dict]:
    out = []
    for idx in sorted(raw):
        logit, r = raw[idx]
        score = _sigmoid(logit)
        if score < min_score:
            continue
        ax, ay, aw, ah = anchors[idx]
        cx = r[0] / INPUT * aw + ax
        cy = r[1] / INPUT * ah + ay
        w = r[2] / INPUT * aw
        h = r[3] / INPUT * ah
        kp = [[r[4 + 2 * k] / INPUT * aw + ax, r[5 + 2 * k] / INPUT * ah + ay] for k in range(4)]
        out.append({"score": score, "box": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], "kp": kp})
    return out


def _iou(a, b) -> float:
    aw, ah = a[2] - a[0], a[3] - a[1]
    bw, bh = b[2] - b[0], b[3] - b[1]
    if min(aw, ah, bw, bh) <= 0:
        return 0.0
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter)


def _py_weighted_nms(dets: list[dict], thr: float = 0.3) -> list[dict]:
    remaining = sorted(dets, key=lambda d: -d["score"])
    out = []
    while remaining:
        top = remaining[0]
        cluster = [d for d in remaining if _iou(top["box"], d["box"]) > thr or d is top]
        remaining = [d for d in remaining if not any(d is c for c in cluster)]
        ws = sum(d["score"] for d in cluster)
        box = [sum(d["score"] * d["box"][i] for d in cluster) / ws for i in range(4)]
        kp = [[sum(d["score"] * d["kp"][k][j] for d in cluster) / ws for j in range(2)] for k in range(4)]
        out.append({"score": top["score"], "box": box, "kp": kp})
    return out


def _py_remove_letterbox(dets: list[dict], w: int, h: int) -> list[dict]:
    side = max(w, h)
    x0, y0 = (w - side) / 2.0, (h - side) / 2.0
    out = []
    for d in dets:
        def fx(u: float) -> float:
            return (x0 + u * side) / w

        def fy(v: float) -> float:
            return (y0 + v * side) / h

        b = d["box"]
        kp = [[fx(p[0]), fy(p[1])] for p in d["kp"]]
        k0 = (kp[0][0] * w, kp[0][1] * h)
        k1 = (kp[1][0] * w, kp[1][1] * h)
        side_px = 2.0 * math.hypot(k1[0] - k0[0], k1[1] - k0[1]) * 1.25
        out.append({"score": d["score"], "box": [fx(b[0]), fy(b[1]), fx(b[2]), fy(b[3])], "kp": kp,
                    "roi": [k0[0], k0[1], side_px]})
    return out


def _anchor_index(stride: int, y: int, x: int, a: int) -> int:
    if stride == 8:
        return (y * 28 + x) * 2 + a
    if stride == 16:
        return 1568 + (y * 14 + x) * 2 + a
    return 1960 + (y * 7 + x) * 6 + a


def _feed(exe: Path, src_w: int, src_h: int, min_score: float, raw: dict[int, tuple[float, list[float]]]) -> dict:
    nums = [src_w, src_h, min_score, len(raw)]
    for idx, (logit, r) in raw.items():
        nums.extend([idx, logit, *r])
    text = " ".join(repr(float(v)) for v in nums)
    proc = subprocess.run([str(exe), "--feed-detector-decode"], input=text, capture_output=True, text=True,
                          timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr)
    return json.loads(proc.stdout.strip())


@unittest.skipUnless(os.name == "nt", "Native Windows detector tests run on Windows")
class TestPoseDetectorMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cli = _build_parity_cli()

    def _assert_det_close(self, cpp: dict, py: dict, tol: float = 2e-5) -> None:
        self.assertAlmostEqual(cpp["score"], py["score"], delta=tol)
        for a, b in zip(cpp["box"], py["box"], strict=True):
            self.assertAlmostEqual(a, b, delta=tol)
        for pa, pb in zip(cpp["kp"], py["kp"], strict=True):
            self.assertAlmostEqual(pa[0], pb[0], delta=tol)
            self.assertAlmostEqual(pa[1], pb[1], delta=tol)
        if "roi" in py:
            for a, b in zip(cpp["roi"], py["roi"], strict=True):
                self.assertAlmostEqual(a, b, delta=max(tol * 640, 1e-3))

    def test_ssd_anchors_golden_and_python_parity(self):
        cpp = _run_cli(self.cli, "--test-ssd-anchors")
        anchors = cpp["anchors"]
        self.assertEqual(cpp["count"], NUM_ANCHORS)
        self.assertEqual(len(anchors), NUM_ANCHORS)
        # First anchor: stride 8 cell (0, 0) -> 0.5 / 28
        self.assertAlmostEqual(anchors[0][0], 0.017857, places=6)
        self.assertAlmostEqual(anchors[0][1], 0.017857, places=6)
        # Two anchors per stride-8 cell, last stride-8 anchor at (27.5/28, 27.5/28)
        self.assertEqual(anchors[0], anchors[1])
        self.assertAlmostEqual(anchors[1567][0], 27.5 / 28, places=6)
        # Stride 16 starts at 1568
        self.assertAlmostEqual(anchors[1568][0], 0.5 / 14, places=6)
        # Merged stride-32 grid (layers 2..4): 6 anchors per cell, starts at 1960, ends at (6.5/7, 6.5/7)
        self.assertAlmostEqual(anchors[1960][0], 0.5 / 7, places=6)
        for a in anchors[1960:1966]:
            self.assertEqual(a, anchors[1960])
        for a in anchors[-6:]:
            self.assertAlmostEqual(a[0], 6.5 / 7, places=6)
            self.assertAlmostEqual(a[1], 6.5 / 7, places=6)
        self.assertTrue(all(a[2] == 1.0 and a[3] == 1.0 for a in anchors))

        py = _py_anchors()
        self.assertEqual(len(py), NUM_ANCHORS)
        for i, (c, p) in enumerate(zip(anchors, py, strict=True)):
            for k in range(4):
                self.assertAlmostEqual(c[k], p[k], places=6, msg=f"anchor {i} field {k}")

    def _handcrafted(self) -> dict[int, tuple[float, list[float]]]:
        a = _anchor_index(8, 14, 10, 0)
        b = _anchor_index(8, 14, 10, 1)
        c = _anchor_index(16, 3, 11, 0)
        low = _anchor_index(8, 1, 22, 0)
        clip = _anchor_index(32, 5, 1, 3)
        return {
            # Person A: two overlapping anchors -> one weighted detection
            a: (2.0, [2.0, -3.0, 60.0, 120.0, 0.0, 10.0, 0.0, -50.0, 0.0, -30.0, 0.0, -60.0]),
            b: (1.0, [6.0, 1.0, 64.0, 116.0, 4.0, 14.0, 2.0, -46.0, 1.0, -26.0, 3.0, -55.0]),
            # Person B: separate
            c: (3.0, [-1.0, 4.0, 40.0, 80.0, 0.5, 12.0, 0.0, -30.0, 0.0, -20.0, 0.0, -35.0]),
            # Below threshold (sigmoid(-1) = 0.27)
            low: (-1.0, [0.0, 0.0, 30.0, 30.0] + [0.0] * 8),
            # Huge logit is clipped to 100 -> score 1.0
            clip: (1000.0, [0.0, 0.0, 20.0, 50.0, 0.0, 5.0, 0.0, -20.0, 0.0, -10.0, 0.0, -25.0]),
        }

    def test_decode_nms_letterbox_vs_python(self):
        raw = self._handcrafted()
        for w, h in ((640, 400), (400, 640), (224, 224)):
            with self.subTest(size=(w, h)):
                cpp = _feed(self.cli, w, h, 0.5, raw)
                anchors = _py_anchors()
                dec = _py_decode(raw, anchors, 0.5)
                self.assertEqual(len(cpp["decoded"]), 4)
                for cd, pd in zip(cpp["decoded"], dec, strict=True):
                    self._assert_det_close(cd, pd)
                final = _py_remove_letterbox(_py_weighted_nms(dec), w, h)
                self.assertEqual(len(cpp["detections"]), 3)
                self.assertEqual(len(final), 3)
                for cd, pd in zip(cpp["detections"], final, strict=True):
                    self._assert_det_close(cd, pd)
                # Sorted by score: clipped (1.0), B (0.95), merged A keeps its top score sigmoid(2)
                scores = [d["score"] for d in cpp["detections"]]
                self.assertAlmostEqual(scores[0], 1.0, places=6)
                self.assertAlmostEqual(scores[1], _sigmoid(3.0), places=6)
                self.assertAlmostEqual(scores[2], _sigmoid(2.0), places=6)

    def test_letterbox_and_roi_geometry(self):
        # One anchor at the letterbox centre, kp0 at centre, kp1 56 px (input) above.
        idx = _anchor_index(32, 3, 3, 0)  # centre (0.5, 0.5)
        raw = {idx: (4.0, [0.0, 0.0, 112.0, 112.0, 0.0, 0.0, 0.0, -56.0, 0.0, -28.0, 0.0, -84.0])}
        cpp = _feed(self.cli, 640, 400, 0.5, raw)
        d = cpp["detections"][0]
        # Input 224 covers a 640x640 square centred on the 640x400 frame (y0 = -120 px)
        self.assertAlmostEqual(d["kp"][0][0], 0.5, places=6)
        self.assertAlmostEqual(d["kp"][0][1], 0.5, places=6)
        self.assertAlmostEqual(d["kp"][1][1], (-120.0 + 0.25 * 640.0) / 400.0, places=6)
        self.assertAlmostEqual(d["box"][1], (-120.0 + 0.25 * 640.0) / 400.0, places=6)
        self.assertAlmostEqual(d["box"][0], 0.25, places=6)
        # ROI: centre kp0 in px, side = 2 * 160 px * 1.25 = 400 px
        self.assertAlmostEqual(d["roi"][0], 320.0, places=3)
        self.assertAlmostEqual(d["roi"][1], 200.0, places=3)
        self.assertAlmostEqual(d["roi"][2], 400.0, places=3)

    def test_threshold_and_empty(self):
        raw = self._handcrafted()
        cpp = _feed(self.cli, 640, 400, 0.99, raw)
        self.assertEqual(len(cpp["detections"]), 1)  # only the clipped score 1.0 survives
        cpp = _feed(self.cli, 640, 400, 0.5, {})
        self.assertEqual(cpp["decoded"], [])
        self.assertEqual(cpp["detections"], [])


def _build_probe(out_dir: Path) -> Path:
    exe = out_dir / "pose_detector_probe.exe"
    native = ROOT_DIR / "native"
    cmd = [
        sys.executable, "-m", "ziglang", "c++",
        "-target", "x86_64-windows-gnu", "-std=c++20", "-O2", "-Wall", "-Wextra", "-municode",
        f"-I{native / 'include'}", f"-I{native / 'common'}",
        "-isystem", str(native / "third_party" / "onnxruntime"),
        str(PROBE_SRC), "-o", str(exe), "-ladvapi32",
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT_DIR), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to compile pose_detector_probe.exe:\n{proc.stderr}")
    return exe


@unittest.skipUnless(os.name == "nt", "Native Windows detector tests run on Windows")
@unittest.skipUnless(
    (ONNX_DIR / "onnxruntime.dll").is_file() and (ONNX_DIR / "models" / "pose_detection.onnx").is_file(),
    "Run packaging/fetch_onnx_runtime.py first (needs onnxruntime.dll + models/pose_detection.onnx)",
)
class TestPoseDetectorOnnxReal(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="lpscam_detector_probe_")
        cls.tmp = Path(cls._tmp.name)
        cls.exe = _build_probe(cls.tmp)
        cls.env = dict(os.environ)
        cls.env["LPSCAM_IPC_NAMESPACE"] = "pose_detector_test"
        cls.env["LPSCAM_ORT_DLL"] = str(ONNX_DIR / "onnxruntime.dll")
        cls.env["LPSCAM_DETECTOR_MODEL"] = str(ONNX_DIR / "models" / "pose_detection.onnx")
        cls.env["LPSCAM_ORT_PROVIDER"] = "cpu"

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _run(self, *args: str) -> dict:
        proc = subprocess.run([str(self.exe), *args], capture_output=True, text=True, timeout=120, env=self.env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout.strip())

    def test_model_io_contract(self):
        io = self._run("--io")
        self.assertEqual(io["input"], {"name": "input_1", "dims": [1, 224, 224, 3]})
        self.assertEqual(io["outputs"], [
            {"name": "Identity", "dims": [1, 2254, 12]},
            {"name": "Identity_1", "dims": [1, 2254, 1]},
        ])
        self.assertEqual(io["provider"], "CPU")

    def test_empty_frame_has_no_person(self):
        frame = self.tmp / "gray.yuy2"
        frame.write_bytes(bytes([128]) * (640 * 400 * 2))
        res = self._run("--detect", str(frame), "640", "400", "0.5")
        self.assertEqual(res["count"], 0)
        self.assertEqual(res["detections"], [])
        self.assertGreater(res["run_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
