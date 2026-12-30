"""Optional learned plane detector (YOLO, via ultralytics) for the tracker.

Off unless the tracker config sets "learned_weights" (see vision/tracker.py).
Only this file imports ultralytics, and only when it's used, so the Pi and
the tests don't need it. Weights ending in .onnx (exported on the laptop, see
tools/pi_yolo_bench.py) run with plain OpenCV instead - no ultralytics needed,
which is how it runs on the Pi. Weights ending in .hef (or an Ultralytics Hailo
export folder holding one) run on the Hailo-8 AI board through HailoRT
(python3-hailort, from `sudo apt install hailo-all`); the box filtering (NMS)
is done on the board, at the score / overlap limits baked in at export.

It runs on the tracker's search window, cut out of the full-resolution frame
(the far plane is only 5-20 px across; shrinking the whole frame would lose
it). Trained with tools/yolo_train.py on crops from tools/yolo_dataset.py.
"""

import cv2
import numpy as np

from vision.detector import Detection


class LearnedDetector:
    def __init__(self, weights, conf=0.25, imgsz=320, device=None, iou=0.7):
        self.conf, self.imgsz, self.device, self.iou = conf, imgsz, device, iou
        self.onnx = str(weights).lower().endswith(".onnx")
        self.hef = _find_hef(weights)
        self._hailo = None
        if self.onnx:
            self.net = cv2.dnn.readNetFromONNX(str(weights))
        elif self.hef:          # open the board now: opening it takes ~80 ms, not mid-flight
            self._hailo = _HailoRunner(self.hef)
        else:
            from ultralytics import YOLO
            self.model = YOLO(str(weights))

    def _letterbox(self, img):
        """As ultralytics: scale to fit imgsz, centre, pad with grey 114.
        Returns (canvas BGR, scale, left, top)."""
        h, w = img.shape[:2]
        r = min(self.imgsz / h, self.imgsz / w)
        nw, nh = round(w * r), round(h * r)
        px, py = (self.imgsz - nw) / 2, (self.imgsz - nh) / 2
        top, left = round(py - 0.1), round(px - 0.1)
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return canvas, r, left, top

    def _detect_onnx(self, img, conf):
        """Same steps as ultralytics: letterbox to imgsz (grey 114 padding), run, keep, NMS."""
        canvas, r, left, top = self._letterbox(img)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True)
        self.net.setInput(blob)
        out = self.net.forward()[0]                  # (4 + classes, anchors): cx, cy, w, h, score
        scores = out[4:].max(axis=0)
        keep = scores >= conf
        if not keep.any():
            return []
        b, sc = out[:4, keep].T, scores[keep]
        b[:, 0] = (b[:, 0] - left) / r
        b[:, 1] = (b[:, 1] - top) / r
        b[:, 2:] /= r
        xywh = [[float(x - bw / 2), float(y - bh / 2), float(bw), float(bh)] for x, y, bw, bh in b]
        idx = cv2.dnn.NMSBoxes(xywh, sc.tolist(), conf, self.iou)
        return [(float(b[i, 0]), float(b[i, 1]), float(b[i, 2]), float(b[i, 3]), float(sc[i]))
                for i in np.array(idx).flatten()]

    def _detect_hef(self, img, conf):
        """Letterbox, run on the Hailo board (NMS on the board), boxes back to image pixels."""
        if self._hailo is None:
            self._hailo = _HailoRunner(self.hef)
        canvas, r, left, top = self._letterbox(img)
        out = []
        for cls_boxes in self._hailo.run(canvas[:, :, ::-1]):        # RGB, like the export
            for y0, x0, y1, x1, sc in np.asarray(cls_boxes).reshape(-1, 5):
                if sc < conf:
                    continue
                X0, X1 = (x0 * self.imgsz - left) / r, (x1 * self.imgsz - left) / r
                Y0, Y1 = (y0 * self.imgsz - top) / r, (y1 * self.imgsz - top) / r
                out.append(((X0 + X1) / 2, (Y0 + Y1) / 2, X1 - X0, Y1 - Y0, float(sc)))
        return out

    def close(self):
        if self._hailo is not None:
            self._hailo.close()
            self._hailo = None

    def detect_crop(self, img, conf=None):
        """Boxes in one image: list of (cx, cy, w, h, confidence), best first, image pixels."""
        conf = self.conf if conf is None else conf
        if self.onnx:
            return sorted(self._detect_onnx(img, conf), key=lambda d: -d[4])
        if self.hef:
            return sorted(self._detect_hef(img, conf), key=lambda d: -d[4])
        r = self.model.predict(img, imgsz=self.imgsz, conf=conf,
                               device=self.device, verbose=False)[0]
        out = [(float((b[0] + b[2]) / 2), float((b[1] + b[3]) / 2), float(b[2] - b[0]),
                float(b[3] - b[1]), float(c))
               for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        return sorted(out, key=lambda d: -d[4])

    def detect(self, frame, roi=None):
        """Plane candidates (Detection, source "learned") in the window roi of a full frame."""
        H, W = frame.shape[:2]
        if roi is None:
            x0, y0, x1, y1 = 0, 0, W, H
        else:
            x0, y0 = max(0, int(roi[0])), max(0, int(roi[1]))
            x1, y1 = min(W, int(roi[2]) + 1), min(H, int(roi[3]) + 1)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return []
        dets = []
        for cx, cy, w, h, c in self.detect_crop(frame[y0:y1, x0:x1]):
            d = Detection(cx + x0, cy + y0, w, h, w * h, 1.0, "learned")
            d.conf = c
            dets.append(d)
        return dets


def _find_hef(weights):
    """The .hef file for weights given as a .hef or as an export folder, else None."""
    from pathlib import Path
    w = Path(weights)
    if w.suffix.lower() == ".hef":
        return w
    if w.is_dir():
        hefs = sorted(w.glob("*.hef"))
        return hefs[0] if hefs else None
    return None


class _HailoRunner:
    """One compiled model on the Hailo board, fed one image at a time (HailoRT)."""

    def __init__(self, hef_path):
        from hailo_platform import (HEF, ConfigureParams, FormatType, HailoStreamInterface,
                                    InferVStreams, InputVStreamParams, OutputVStreamParams,
                                    VDevice)
        self.hef = HEF(str(hef_path))
        self.dev = VDevice()
        params = ConfigureParams.create_from_hef(self.hef, interface=HailoStreamInterface.PCIe)
        self.group = self.dev.configure(self.hef, params)[0]
        ivp = InputVStreamParams.make(self.group, format_type=FormatType.UINT8)
        ovp = OutputVStreamParams.make(self.group, format_type=FormatType.FLOAT32)
        self.in_name = self.hef.get_input_vstream_infos()[0].name
        self.out_name = self.hef.get_output_vstream_infos()[0].name
        self._pipe = InferVStreams(self.group, ivp, ovp)
        self.pipe = self._pipe.__enter__()
        self._act = self.group.activate(self.group.create_params())
        self._act.__enter__()
        # one dummy run now: the first run sets up buffers (~70 ms) and would
        # otherwise stall the frame loop the first time the plane is tracked
        shape = self.hef.get_input_vstream_infos()[0].shape
        self.run(np.zeros(shape, np.uint8))

    def run(self, rgb):
        """rgb: imgsz x imgsz x 3 uint8. Returns, per class, boxes (y0, x0, y1, x1, score) 0-1."""
        res = self.pipe.infer({self.in_name: np.ascontiguousarray(rgb)[np.newaxis]})
        return res[self.out_name][0]

    def close(self):
        self._act.__exit__(None, None, None)
        self._pipe.__exit__(None, None, None)
        self.dev.release()


class AsyncLearned:
    """Runs a learned detector's detect(frame, roi) beside the tracker, so a frame
    never waits for it (tracker setting learned_async; docs/TUNING_LOG.md 3.10d).

    submit(frame, roi, t) hands over the window only when the worker is free
    (returns False otherwise). poll() returns (detections, t) of a finished
    call once, then None until the next one finishes.

    lag_frames > 0: no thread. A stand-in for scoring replays the same way every
    run: the call is made at once, but its answer is only released by the
    lag_frames-th poll() after it (and no new call starts before that), like a
    detector that takes lag_frames frames to answer.
    """

    def __init__(self, detector, lag_frames=0):
        self.det, self.lag = detector, int(lag_frames)
        self.calls = 0
        self._busy = False
        self._result = None                  # (detections, t) waiting to be polled
        self._countdown = 0
        if self.lag <= 0:
            import threading
            self._cv = threading.Condition()
            self._job = None
            self._stop = False
            self._thread = threading.Thread(target=self._work, daemon=True)
            self._thread.start()

    def _run(self, crop, x0, y0, t):
        dets = self.det.detect(crop, None)
        for d in dets:
            d.cx += x0
            d.cy += y0
        return dets, t

    def _work(self):
        while True:
            with self._cv:
                while self._job is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                job = self._job
            res = self._run(*job)
            with self._cv:
                self._result, self._job, self._busy = res, None, False

    def busy(self):
        return self._busy

    def submit(self, frame, roi, t):
        if self._busy:
            return False
        self.calls += 1
        if self.lag > 0:                     # same thread: no copy needed
            self._busy = True
            self._result, self._countdown = (self.det.detect(frame, roi), t), self.lag
            return True
        H, W = frame.shape[:2]
        if roi is None:
            x0, y0, x1, y1 = 0, 0, W, H
        else:
            x0, y0 = max(0, int(roi[0])), max(0, int(roi[1]))
            x1, y1 = min(W, int(roi[2]) + 1), min(H, int(roi[3]) + 1)
        if x1 - x0 < 8 or y1 - y0 < 8:
            self.calls -= 1
            return False
        crop = frame[y0:y1, x0:x1].copy()    # the caller may reuse the frame buffer
        self._busy = True
        with self._cv:
            self._job = (crop, x0, y0, t)
            self._cv.notify()
        return True

    def poll(self):
        if self.lag > 0:
            if self._result is None:
                return None
            self._countdown -= 1
            if self._countdown > 0:
                return None
            res, self._result, self._busy = self._result, None, False
            return res
        with self._cv:
            res, self._result = self._result, None
        return res

    def close(self):
        if self.lag <= 0:
            with self._cv:
                self._stop = True
                self._cv.notify()
            # wait for a call in progress: exiting mid-call kills OpenCV's
            # threads ("terminate called without an active exception")
            self._thread.join(timeout=2.0)
        if hasattr(self.det, "close"):
            self.det.close()                # frees the Hailo board, if used
