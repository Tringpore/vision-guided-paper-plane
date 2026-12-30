"""Video labelling tool: mark where the plane and target are, frame by frame.

Usage:
    python tools/label_tool.py data/flight01.mp4 [--step 5] [--mode single|wings]

Drag a box around the object (or single-click its centre), step forward a few
frames, repeat. Frames in between are filled in by interpolation.

--mode picks what you label, matching how the plane is marked: one marker
("single") or a left and right wing ("wings"). By default it follows
plane_mode in config/detector.json.

Labels save automatically to labels/<video name>.json. A per-frame CSV
(labels/<video name>.csv) is written when you press e or quit.
If a matching <video name>_pts.txt from rpicam-vid --save-pts sits next to the
video, its real frame times go into the CSV.

Press h in the window for the list of keys.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import screen  # noqa: E402
from frames import FrameReader  # noqa: E402
from labels import CLASSES_FOR_MODE, LabelSet, load_timestamps  # noqa: E402
from suggest import track_box  # noqa: E402
from vision.detector import load_config  # noqa: E402

WIN = "label"
ZOOM_WIN = "zoom"
COLOURS = {"plane": (60, 220, 60), "wing_left": (180, 105, 255),       # BGR
           "wing_right": (60, 255, 170), "target": (0, 160, 255)}
HIDDEN_COLOUR = (60, 60, 230)
# On-screen sizes below are for 100 % display scaling; they're multiplied by
# the scaling factor (ui), so text stays readable on high-DPI screens.
TIMELINE_H = 30
ZOOM_HALF = 40      # zoom window shows +/- this many video pixels around the cursor
ZOOM_SIZE = 320     # zoom window size on screen
CLICK_PX = 4        # mouse moves shorter than this count as a click, not a drag
SUGGEST_MAX_GAP = 60    # don't suggest from a label more than this many frames back
SUGGEST_COLOUR = (0, 255, 255)

HELP = [
    "Enter         accept suggested boxes, go to next step",
    "g             box suggestions on / off",
    "drag          box around object",
    "click         mark centre only",
    "              (works in zoom window too, more precise)",
    "right-click   delete label",
    "a / d         back / forward 1 frame",
    "A / D         back / forward 'step' frames",
    "[ / ]         smaller / bigger step",
    "space         play / pause",
    "t             switch what you're labelling",
    "r             repeat previous label here",
    "n             mark not visible here",
    "x             delete label",
    "f             auto-advance after labelling",
    "              (wings: left -> right -> next frame)",
    "e             export CSV now",
    "h             show / hide this help",
    "Esc           save, export and quit",
]


class LabelApp:
    def __init__(self, video, out_dir, step, max_w, max_h, mode="single", ui=1.0):
        self.video = Path(video)
        self.mode = mode
        self.ui = ui
        self.zoom_size = self.px(ZOOM_SIZE)
        self.timeline_h = self.px(TIMELINE_H)
        self.classes = CLASSES_FOR_MODE[mode]
        self.reader = FrameReader(self.video)
        r = self.reader

        self.json_path = Path(out_dir) / f"{self.video.stem}.json"
        self.csv_path = Path(out_dir) / f"{self.video.stem}.csv"
        pts = self.video.with_name(f"{self.video.stem}_pts.txt")
        self.timestamps = load_timestamps(pts) if pts.exists() else None

        if self.json_path.exists():
            self.labels = LabelSet.load(self.json_path)
            self.labels.meta["frame_count"] = r.count
            print(f"Loaded existing labels from {self.json_path}")
        else:
            self.labels = LabelSet(self.video.name, r.count, r.width, r.height, r.fps)

        self.scale = min(1.0, max_w / r.width, max_h / r.height)
        self.disp_w = int(r.width * self.scale)
        self.disp_h = int(r.height * self.scale)

        self.frame = 0
        self.cls = self.classes[0]
        self.step = step
        self.suggest_on = True
        self._suggest_cache = (None, {})    # (frame, {class: (label, score)})
        self.playing = False
        self.auto_advance = False
        self.show_help = False
        self.mouse = None           # cursor position in video pixels
        self.zoom_origin = None     # video pixel at the zoom window's top-left
        self.drag_win = None        # window the current drag started in
        self.drag_start = None      # drag start, in that window's pixels
        self.drag_now = None
        self.message = ""
        self.message_until = 0.0
        self._disp_cache = (None, None)

    # ---- helpers ----

    def px(self, n):
        """A size given for 100 % display scaling, in screen pixels."""
        return max(1, int(round(n * self.ui)))

    def to_video(self, x, y):
        return x / self.scale, y / self.scale

    def to_disp(self, x, y):
        return int(round(x * self.scale)), int(round(y * self.scale))

    def go(self, frame):
        self.frame = max(0, min(self.reader.count - 1, frame))

    def say(self, text, seconds=1.5):
        self.message = text
        self.message_until = time.monotonic() + seconds

    def suggestions(self):
        """Suggested boxes for this frame: {class: (label, match score)}.

        Each unlabelled class is followed from its most recent box label, if
        that's recent and the object wasn't marked hidden since.
        """
        if not self.suggest_on or self.playing:
            return {}
        if self._suggest_cache[0] == self.frame:
            return self._suggest_cache[1]
        out, failed = {}, False
        for cls in self.classes:
            if cls == "target" or self.frame in self.labels.labels[cls]:
                continue        # the target doesn't move; labelled frames need nothing
            earlier = [k for k in self.labels.keyframes(cls) if k < self.frame]
            if not earlier or self.frame - earlier[-1] > SUGGEST_MAX_GAP:
                continue
            lab = self.labels.labels[cls][earlier[-1]]
            if lab.get("hidden") or "w" not in lab:
                continue
            hit = track_box(self.reader.get, earlier[-1],
                            (lab["cx"], lab["cy"], lab["w"], lab["h"]), self.frame)
            if hit and self.looks_stuck(cls, earlier, hit):
                hit = None
            if hit:
                cx, cy, w, h, score = hit
                out[cls] = ({"cx": round(cx, 1), "cy": round(cy, 1),
                             "w": round(w, 1), "h": round(h, 1)}, score)
            else:
                failed = True
        # The wings are attached: if one was lost, the other's box has likely
        # slipped off too (flight08, frame 140), so suggest neither.
        if failed and self.mode == "wings":
            out = {}
        self._suggest_cache = (self.frame, out)
        return out

    def looks_stuck(self, cls, earlier, hit):
        """True if the box was moving but the suggestion has stopped dead.

        A plane can't stop mid-air: that means a tiny box has latched onto
        still background (seen at the far end of flight02).
        """
        if len(earlier) < 2:
            return False
        a, b = (self.labels.labels[cls][k] for k in earlier[-2:])
        if a.get("hidden") or b.get("hidden"):
            return False
        before = math.dist((a["cx"], a["cy"]), (b["cx"], b["cy"])) / (earlier[-1] - earlier[-2])
        now = math.dist((b["cx"], b["cy"]), hit[:2]) / (self.frame - earlier[-1])
        return before > 1.0 and now < 0.1 * before     # px per frame

    def accept_suggestions(self):
        sugg = self.suggestions()
        for cls, (lab, _) in sugg.items():
            self.labels.labels[cls][self.frame] = dict(lab)
        if sugg:
            self.labels.save(self.json_path)
            self._suggest_cache = (None, {})
            self.say(f"accepted {len(sugg)}")
        else:
            self.say("no suggestions here")
        self.cls = self.classes[0]
        self.go(self.frame + self.step)

    def edited(self, text, advance=True):
        self.labels.save(self.json_path)
        self._suggest_cache = (None, {})    # labels changed: suggestions may too
        self.say(text)
        if not (self.auto_advance and advance):
            return
        # Wings: label the left wing, then the right wing on the same frame,
        # then move on.
        if self.cls == "wing_left":
            self.cls = "wing_right"
        elif self.cls == "wing_right":
            self.cls = "wing_left"
            self.go(self.frame + self.step)
        else:
            self.go(self.frame + self.step)

    def roll_here(self):
        """Roll from the two wing labels on this frame (degrees), if both known."""
        if self.mode != "wings":
            return None
        left, _ = self.labels.resolve("wing_left", self.frame)
        right, _ = self.labels.resolve("wing_right", self.frame)
        if not (left and right):
            return None
        return left, right, math.degrees(math.atan2(right["cy"] - left["cy"],
                                                    right["cx"] - left["cx"]))

    def frame_time_ms(self, frame):
        if self.timestamps and frame < len(self.timestamps):
            return self.timestamps[frame]
        return frame * 1000.0 / self.reader.fps

    # ---- mouse ----

    def on_mouse(self, event, x, y, flags, _):
        if y >= self.disp_h:    # timeline strip: click or drag to seek
            if event == cv2.EVENT_LBUTTONDOWN or (
                    event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON):
                self.go(round(x / max(1, self.disp_w - 1) * (self.reader.count - 1)))
            return

        self.mouse = self.to_video(x, y)
        self.handle_drag(WIN, event, x, y, self.to_video)

    def on_zoom_mouse(self, event, x, y, flags, _):
        # The zoom view stops following the cursor while it is in this window,
        # so labels can be placed here with sub-pixel precision.
        if self.zoom_origin is None:
            return
        zx0, zy0 = self.zoom_origin
        z = self.zoom_size / (2 * ZOOM_HALF)
        self.handle_drag(ZOOM_WIN, event, x, y, lambda u, v: (zx0 + u / z, zy0 + v / z))

    def handle_drag(self, window, event, x, y, to_video):
        """Click = point label, drag = box label. x, y are in window pixels."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_win = window
            self.drag_start = self.drag_now = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start and self.drag_win == window:
            self.drag_now = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start and self.drag_win == window:
            (x0, y0), self.drag_start = self.drag_start, None
            if abs(x - x0) < CLICK_PX and abs(y - y0) < CLICK_PX:
                self.labels.set_point(self.cls, self.frame, *to_video(x, y))
                self.edited(f"{self.cls}: point")
            else:
                self.labels.set_box(self.cls, self.frame, *to_video(x0, y0), *to_video(x, y))
                self.edited(f"{self.cls}: box")
        elif event == cv2.EVENT_RBUTTONDOWN:
            if self.labels.delete(self.cls, self.frame):
                self.edited(f"{self.cls}: deleted", advance=False)

    # ---- keys ----

    def handle_key(self, k):
        """Returns False when the user wants to quit."""
        last = self.reader.count - 1
        if k == "\x1b":
            return False
        elif k in ("\r", "\n"):
            self.accept_suggestions()
        elif k == "g":
            self.suggest_on = not self.suggest_on
            self._suggest_cache = (None, {})
            self.say(f"suggestions {'on' if self.suggest_on else 'off'}")
        elif k == "d":
            self.go(self.frame + 1)
        elif k == "a":
            self.go(self.frame - 1)
        elif k == "D":
            self.go(self.frame + self.step)
        elif k == "A":
            self.go(self.frame - self.step)
        elif k == "]":
            self.step += 1
            self.say(f"step = {self.step}")
        elif k == "[":
            self.step = max(1, self.step - 1)
            self.say(f"step = {self.step}")
        elif k == " ":
            self.playing = not self.playing
            if self.playing and self.frame >= last:
                self.go(0)
        elif k == "t":
            self.cls = self.classes[(self.classes.index(self.cls) + 1) % len(self.classes)]
            self.say(f"labelling: {self.cls}")
        elif k == "r":
            if self.labels.copy_previous(self.cls, self.frame):
                self.edited(f"{self.cls}: copied previous")
            else:
                self.say("no earlier label to copy")
        elif k == "n":
            self.labels.set_hidden(self.cls, self.frame)
            self.edited(f"{self.cls}: not visible")
        elif k == "x":
            if self.labels.delete(self.cls, self.frame):
                self.edited(f"{self.cls}: deleted", advance=False)
        elif k == "f":
            self.auto_advance = not self.auto_advance
            self.say(f"auto-advance {'on' if self.auto_advance else 'off'}")
        elif k == "e":
            self.export()
        elif k == "h":
            self.show_help = not self.show_help
        return True

    # ---- drawing ----

    def base_image(self):
        if self._disp_cache[0] == self.frame:
            return self._disp_cache[1]
        img = self.reader.get(self.frame)
        if img is None:
            img = np.zeros((self.reader.height, self.reader.width, 3), np.uint8)
        if self.scale < 1.0:
            img = cv2.resize(img, (self.disp_w, self.disp_h), interpolation=cv2.INTER_AREA)
        self._disp_cache = (self.frame, img)
        return img

    def draw_label(self, img, cls, lab, src, to_px):
        """Draw one label. to_px maps video coords to image coords."""
        colour = COLOURS[cls]
        thick = self.px(2 if src == "key" else 1)
        cx, cy = to_px(lab["cx"], lab["cy"])
        if "w" in lab:
            x0, y0 = to_px(lab["cx"] - lab["w"] / 2, lab["cy"] - lab["h"] / 2)
            x1, y1 = to_px(lab["cx"] + lab["w"] / 2, lab["cy"] + lab["h"] / 2)
            cv2.rectangle(img, (x0, y0), (x1, y1), colour, thick)
        cv2.drawMarker(img, (cx, cy), colour, cv2.MARKER_CROSS, self.px(12), thick)

    def draw_suggestion(self, img, cls, lab, to_px):
        """A suggested box: yellow outline with a corner tag in the class colour."""
        x0, y0 = to_px(lab["cx"] - lab["w"] / 2, lab["cy"] - lab["h"] / 2)
        x1, y1 = to_px(lab["cx"] + lab["w"] / 2, lab["cy"] + lab["h"] / 2)
        cv2.rectangle(img, (x0, y0), (x1, y1), SUGGEST_COLOUR, self.px(1))
        cv2.rectangle(img, (x0, y0), (x0 + self.px(6), y0 + self.px(6)), COLOURS[cls], -1)

    def text(self, img, s, org, colour=(255, 255, 255), scale=0.5):
        scale *= self.ui
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), self.px(3), cv2.LINE_AA)
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, self.px(1), cv2.LINE_AA)

    def draw_timeline(self):
        th = self.timeline_h
        bar = np.full((th, self.disp_w, 3), 40, np.uint8)
        n = max(1, self.reader.count - 1)
        to_x = lambda f: int(f / n * (self.disp_w - 1))
        row_h = th // len(self.classes)
        for row, cls in enumerate(self.classes):    # one row per class, target last
            for f, lab in self.labels.labels[cls].items():
                colour = HIDDEN_COLOUR if lab.get("hidden") else COLOURS[cls]
                cv2.line(bar, (to_x(f), row * row_h + 1), (to_x(f), (row + 1) * row_h - 1),
                         colour, self.px(1))
        x = to_x(self.frame)
        cv2.line(bar, (x, 0), (x, th - 1), (255, 255, 255), self.px(2))
        return bar

    def render(self):
        img = self.base_image().copy()
        P = self.px

        states = []
        for cls in self.classes:
            lab, src = self.labels.resolve(cls, self.frame)
            if lab:
                self.draw_label(img, cls, lab, src, self.to_disp)
            states.append(f"{cls}: {src or '-'}")
        wings = self.roll_here()
        if wings:
            left, right, roll = wings
            cv2.line(img, self.to_disp(left["cx"], left["cy"]),
                     self.to_disp(right["cx"], right["cy"]), (255, 255, 255), P(1))
            states.append(f"roll {roll:+.1f} deg")
        sugg = self.suggestions()
        for cls, (lab, score) in sugg.items():
            self.draw_suggestion(img, cls, lab, self.to_disp)
        if sugg:
            states.append(f"SUGGESTED {len(sugg)} - Enter to accept")

        if self.drag_start and self.drag_win == WIN:
            cv2.rectangle(img, self.drag_start, self.drag_now, COLOURS[self.cls], P(1))

        cv2.rectangle(img, (0, 0), (self.disp_w, P(48)), (0, 0, 0), -1)
        status = (f"frame {self.frame + 1}/{self.reader.count}   "
                  f"t={self.frame_time_ms(self.frame):.0f} ms   step {self.step}   "
                  f"{'PLAYING   ' if self.playing else ''}"
                  f"{'AUTO-ADVANCE   ' if self.auto_advance else ''}"
                  + "   ".join(states))
        self.text(img, f"labelling: {self.cls.upper()}", (P(8), P(18)), COLOURS[self.cls], 0.55)
        self.text(img, status, (P(8), P(40)))
        if time.monotonic() < self.message_until:
            self.text(img, self.message, (self.disp_w - P(300), P(18)), (0, 255, 255), 0.55)

        if self.show_help:
            y0 = P(64)
            cv2.rectangle(img, (P(8), y0), (P(480), y0 + P(20) * len(HELP) + P(10)), (0, 0, 0), -1)
            for i, line in enumerate(HELP):
                self.text(img, line, (P(16), y0 + P(22) + P(20) * i))
        elif self.frame == 0 and not any(self.labels.labels.values()):
            self.text(img, "press h for help", (P(8), P(70)), (0, 255, 255))

        cv2.imshow(WIN, np.vstack([img, self.draw_timeline()]))
        self.render_zoom()

    def render_zoom(self):
        """Magnified view around the cursor, for placing labels precisely."""
        full = self.reader.get(self.frame)
        if self.mouse is None or full is None:
            return
        mx, my = int(self.mouse[0]), int(self.mouse[1])
        x0, y0 = mx - ZOOM_HALF, my - ZOOM_HALF
        self.zoom_origin = (x0, y0)
        size = 2 * ZOOM_HALF
        crop = np.zeros((size, size, 3), np.uint8)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(full.shape[1], x0 + size), min(full.shape[0], y0 + size)
        if sx1 > sx0 and sy1 > sy0:
            crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = full[sy0:sy1, sx0:sx1]

        zs = self.zoom_size
        z = zs / size
        zoom = cv2.resize(crop, (zs, zs), interpolation=cv2.INTER_NEAREST)
        to_zoom = lambda x, y: (int(round((x - x0) * z)), int(round((y - y0) * z)))
        for cls in self.classes:
            lab, src = self.labels.resolve(cls, self.frame)
            if lab:
                self.draw_label(zoom, cls, lab, src, to_zoom)
        for cls, (lab, _) in self.suggestions().items():
            self.draw_suggestion(zoom, cls, lab, to_zoom)
        if self.drag_start and self.drag_win == ZOOM_WIN:
            cv2.rectangle(zoom, self.drag_start, self.drag_now, COLOURS[self.cls], self.px(1))
        c = zs // 2
        cv2.line(zoom, (c, 0), (c, zs), (255, 255, 255), 1)
        cv2.line(zoom, (0, c), (zs, c), (255, 255, 255), 1)
        self.text(zoom, f"x={self.mouse[0]:.0f} y={self.mouse[1]:.0f}", (self.px(6), zs - self.px(8)))
        cv2.imshow(ZOOM_WIN, zoom)

    # ---- main loop ----

    def export(self):
        self.labels.save(self.json_path)
        self.labels.export_csv(self.csv_path, self.timestamps)
        self.say(f"exported {self.csv_path.name}")

    def run(self, zoom_pos=None):
        """zoom_pos: (x, y) screen position for the zoom window, beside the video."""
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.namedWindow(ZOOM_WIN, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(WIN, 0, 0)
        if zoom_pos:
            cv2.moveWindow(ZOOM_WIN, *zoom_pos)
        cv2.setMouseCallback(WIN, self.on_mouse)
        cv2.setMouseCallback(ZOOM_WIN, self.on_zoom_mouse)
        frame_ms = max(1, int(1000 / self.reader.fps))

        while True:
            self.render()
            key = cv2.waitKey(frame_ms if self.playing else 20)
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            if self.playing:
                if self.frame >= self.reader.count - 1:
                    self.playing = False
                else:
                    self.go(self.frame + 1)
            if key != -1 and not self.handle_key(chr(key & 0xFF)):
                break

        self.export()
        cv2.destroyAllWindows()
        print(f"Labels: {self.json_path}\nCSV:    {self.csv_path}")


def main():
    p = argparse.ArgumentParser(description="Label plane and target positions in a video.")
    p.add_argument("video", help="video file, e.g. data/flight01.mp4")
    p.add_argument("--out", default=REPO / "labels", help="folder for label files (default: labels/)")
    p.add_argument("--step", type=int, default=5, help="frames moved by A / D (default: 5)")
    p.add_argument("--mode", choices=sorted(CLASSES_FOR_MODE),
                   help="single marker or two wings (default: plane_mode in config/detector.json)")
    p.add_argument("--max-width", type=int, help="largest video width on screen (default: fit screen)")
    p.add_argument("--max-height", type=int, help="largest video height on screen (default: fit screen)")
    a = p.parse_args()
    mode = a.mode or load_config(REPO / "config" / "detector.json")["plane_mode"]

    # Video on the left, zoom window to its right, everything inside the screen.
    scr = screen.setup()
    zoom_w = scr.px(ZOOM_SIZE)
    max_w = a.max_width or scr.width - zoom_w - scr.px(40)
    max_h = a.max_height or scr.height - scr.px(TIMELINE_H) - scr.px(50)   # title bar + margin
    app = LabelApp(a.video, a.out, a.step, max_w, max_h, mode, ui=scr.ui)
    app.run(zoom_pos=(app.disp_w + scr.px(20), 0))


if __name__ == "__main__":
    main()
