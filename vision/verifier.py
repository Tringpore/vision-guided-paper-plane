"""Plane checker: says whether a colour candidate is the plane or something
else (a poster, lettering, people, glass). Off unless the tracker config sets
"verify_weights" (see vision/tracker.py).

A small image classifier (ultralytics YOLO11n-cls, 96 x 96 px, classes
"not_plane" / "plane"), trained on crops of the colour detector's candidates in
recorded flights (TUNING_LOG 3.11). Weights ending in .hef run on the Hailo-8
board (compiled with tools/hailo_export_checker.py; the softmax over the two
outputs is done here); .onnx runs with plain OpenCV; .pt with ultralytics.
"""

import cv2
import numpy as np


def candidate_crop(frame, cx, cy, w, size=96):
    """Square crop around a candidate, 2.6 x its width (at least 64 px), as in training."""
    h = int(max(32, 1.3 * w))
    # Same pixels as reflect-padding the whole frame by h and cutting there, but only
    # the window is padded (padding the whole 2304x1296 frame cost ~10 ms per check).
    H, W = frame.shape[:2]
    x0, y0 = int(cx) - h, int(cy) - h
    x1, y1 = x0 + 2 * h, y0 + 2 * h
    c = frame[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    t, b, l, r = max(0, -y0), max(0, y1 - H), max(0, -x0), max(0, x1 - W)
    if t or b or l or r:
        c = cv2.copyMakeBorder(c, t, b, l, r, cv2.BORDER_REFLECT)
    k = (2 * h) // (4 * size)
    if k >= 2:      # big close-up: a whole-number box shrink first (fast), ~12 -> ~2 ms on the Pi
        n = (2 * h) // k * k
        c = cv2.resize(c[:n, :n], (n // k, n // k), interpolation=cv2.INTER_AREA)
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)


class PlaneVerifier:
    PLANE = 1           # class order is alphabetical: 0 = not_plane, 1 = plane

    def __init__(self, weights, imgsz=96):
        self.imgsz = imgsz
        self.onnx = str(weights).lower().endswith(".onnx")
        self.hailo = None
        if str(weights).lower().endswith(".hef"):
            from vision.learned import _HailoRunner
            self.hailo = _HailoRunner(weights)
            import atexit
            atexit.register(self.close)     # an open Hailo device at exit crashes Python
            self.hailo.run(np.zeros((imgsz, imgsz, 3), np.uint8))   # warm-up: the first call is ~100 ms
        elif self.onnx:
            self.net = cv2.dnn.readNetFromONNX(str(weights))
        else:
            from ultralytics import YOLO
            self.model = YOLO(str(weights))
            self.PLANE = [k for k, v in self.model.names.items() if v == "plane"][0]

    def prob(self, frame, cx, cy, w):
        """Probability that the candidate at (cx, cy), w px wide, is the plane."""
        img = candidate_crop(frame, cx, cy, w, self.imgsz)
        if self.hailo is not None:
            z = np.ravel(self.hailo.run(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))).astype(np.float64)
            e = np.exp(z - z.max())
            return float(e[self.PLANE] / e.sum())
        if self.onnx:
            self.net.setInput(cv2.dnn.blobFromImage(img, 1 / 255.0, (self.imgsz, self.imgsz), swapRB=True))
            return float(np.ravel(self.net.forward())[self.PLANE])
        r = self.model.predict(img, imgsz=self.imgsz, verbose=False)[0]
        return float(r.probs.data[self.PLANE])

    def close(self):
        if self.hailo is not None:
            self.hailo.close()
            self.hailo = None
