"""Label storage, interpolation and CSV export for the labelling tool.

Labels are stored per object class as keyframes. The classes in use depend
on how the plane is marked (the detector's plane_mode):
    single: "plane", "target"
    wings:  "wing_left", "wing_right", "target"
Each keyframe is one of:
    frame index -> {"cx", "cy"}                 a point (size unknown)
    frame index -> {"cx", "cy", "w", "h"}       a box (centre + size)
    frame index -> {"hidden": True}             object not visible here

Frames between two visible keyframes are filled in by straight-line
interpolation. A hidden keyframe breaks the line, so nothing is guessed
across a gap where the object was out of view.
"""

import bisect
import csv
import json
from pathlib import Path

CLASSES = ("plane", "wing_left", "wing_right", "target")
CLASSES_FOR_MODE = {
    "single": ("plane", "target"),
    "wings": ("wing_left", "wing_right", "target"),
}

# The target does not move, so its label is held before the first and after
# the last keyframe. The plane is only filled in between keyframes.
HOLD_ENDS = {"plane": False, "wing_left": False, "wing_right": False, "target": True}


class LabelSet:
    def __init__(self, video, frame_count, width, height, fps):
        self.meta = {
            "video": video,
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "fps": fps,
        }
        self.labels = {c: {} for c in CLASSES}

    # ---- editing ----

    def set_box(self, cls, frame, x0, y0, x1, y1):
        """Store a box given two opposite corners."""
        self.labels[cls][frame] = {
            "cx": round((x0 + x1) / 2, 1),
            "cy": round((y0 + y1) / 2, 1),
            "w": round(abs(x1 - x0), 1),
            "h": round(abs(y1 - y0), 1),
        }

    def set_point(self, cls, frame, x, y):
        self.labels[cls][frame] = {"cx": round(x, 1), "cy": round(y, 1)}

    def set_hidden(self, cls, frame):
        self.labels[cls][frame] = {"hidden": True}

    def copy_previous(self, cls, frame):
        """Copy the nearest earlier visible keyframe onto this frame."""
        prev = self.previous_visible(cls, frame)
        if prev is None:
            return False
        self.labels[cls][frame] = dict(self.labels[cls][prev])
        return True

    def delete(self, cls, frame):
        return self.labels[cls].pop(frame, None) is not None

    # ---- queries ----

    def keyframes(self, cls):
        return sorted(self.labels[cls])

    def previous_visible(self, cls, frame):
        for k in reversed(self.keyframes(cls)):
            if k < frame and not self.labels[cls][k].get("hidden"):
                return k
        return None

    def resolve(self, cls, frame):
        """Label for any frame. Returns (label, source).

        source is "key", "interp", "hold", "hidden" or None (unknown).
        """
        keys = self.keyframes(cls)
        if not keys:
            return None, None
        if frame in self.labels[cls]:
            lab = self.labels[cls][frame]
            return (None, "hidden") if lab.get("hidden") else (lab, "key")

        i = bisect.bisect_left(keys, frame)
        before = self.labels[cls][keys[i - 1]] if i > 0 else None
        after = self.labels[cls][keys[i]] if i < len(keys) else None

        if before is not None and after is not None:
            if before.get("hidden") or after.get("hidden"):
                return None, None
            f0, f1 = keys[i - 1], keys[i]
            a = (frame - f0) / (f1 - f0)
            lab = {k: round(before[k] + a * (after[k] - before[k]), 1)
                   for k in ("cx", "cy", "w", "h")
                   if k in before and k in after}
            return lab, "interp"

        if HOLD_ENDS[cls]:
            edge = before if before is not None else after
            if not edge.get("hidden"):
                return dict(edge), "hold"
        return None, None

    # ---- files ----

    def save(self, path):
        data = {
            "meta": self.meta,
            "labels": {c: {str(f): lab for f, lab in sorted(self.labels[c].items())}
                       for c in CLASSES},
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, indent=1))

    @classmethod
    def load(cls_, path):
        data = json.loads(Path(path).read_text())
        m = data["meta"]
        ls = cls_(m["video"], m["frame_count"], m["width"], m["height"], m["fps"])
        for c in CLASSES:
            ls.labels[c] = {int(f): lab for f, lab in data["labels"].get(c, {}).items()}
        return ls

    def export_csv(self, path, timestamps_ms=None):
        """One row per frame with keyframes and interpolated values filled in."""
        fields = ["frame", "t_ms"]
        for c in CLASSES:
            fields += [f"{c}_{k}" for k in ("cx", "cy", "w", "h", "src")]

        fps = self.meta["fps"] or 30.0
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(fields)
            for frame in range(self.meta["frame_count"]):
                if timestamps_ms is not None and frame < len(timestamps_ms):
                    t = timestamps_ms[frame]
                else:
                    t = round(frame * 1000.0 / fps, 3)
                row = [frame, t]
                for c in CLASSES:
                    lab, src = self.resolve(c, frame)
                    lab = lab or {}
                    row += [lab.get(k, "") for k in ("cx", "cy", "w", "h")] + [src or ""]
                w.writerow(row)


def load_timestamps(path):
    """Read an rpicam-vid --save-pts file (one time in ms per line, '#' comments).

    Times are shifted so the first frame is at 0 ms.
    """
    times = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            times.append(float(line))
    return [round(t - times[0], 3) for t in times] if times else []
