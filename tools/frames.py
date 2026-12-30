"""Random access to the frames of a video file (shared by the offline tools)."""

from collections import OrderedDict

import cv2


class FrameReader:
    """Random access to video frames, with a small cache of recent frames."""

    def __init__(self, path, cache_size=40):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise SystemExit(f"Could not open video: {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.next_idx = 0           # frame that the next cap.read() returns
        self.cache = OrderedDict()
        self.cache_size = cache_size

        # The frame count in the file header can be slightly off; trim it to
        # the last frame that actually decodes.
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        while self.count > 0 and self.get(self.count - 1) is None:
            self.count -= 1
        if self.count == 0:
            raise SystemExit(f"No readable frames in: {path}")

    def get(self, idx):
        if idx in self.cache:
            self.cache.move_to_end(idx)
            return self.cache[idx]

        # Small jumps forward: decode through (exact). Otherwise seek.
        if self.next_idx is not None and self.next_idx < idx <= self.next_idx + 15:
            while self.next_idx < idx:
                if not self.cap.grab():
                    return None
                self.next_idx += 1
        elif idx != self.next_idx:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)

        ok, frame = self.cap.read()
        if not ok:
            self.next_idx = None    # position unknown; force a seek next time
            return None
        self.next_idx = idx + 1
        self.cache[idx] = frame
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return frame
