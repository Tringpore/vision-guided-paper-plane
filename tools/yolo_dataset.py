"""Export the labelled flights as a YOLO dataset (one class: "plane").

    python tools/yolo_dataset.py                  # -> results/yolo/data (git-ignored)
    python tools/yolo_dataset.py --wings          # -> results/yolo/data_wings

--wings: the same crops (same seed), but two classes, 0 = left wing (pink) and
1 = right wing (teal), one box per wing label, so roll can be read off the
line between the two box centres, as colour does.

What it makes, per labelled flight:
  - positive crops: square, full-resolution cut-outs around the plane, the size
    of the tracker's search window (about 1.5 x plane width + 20 px, at least
    80 px) times 1-2.5, with the plane off-centre by up to a quarter of the
    crop. The far plane is 5-20 px across; shrinking the whole 2304 px frame to
    YOLO's 320-640 px would leave it 2-5 px, so the model is trained on what
    the tracker would actually show it: the search window.
  - negative crops (no plane): one just below the plane (where its shadow and
    people's feet are), one somewhere else in the frame, and two random crops
    from frames marked "hidden".
  - from empty01: random crops away from the bottom edge (the plane sits at
    the bottom edge of that clip, so it isn't really empty).

The plane's box is the box around both wing labels. Frames are skipped when
the labels can't give a reliable box: point labels (very far, no size), only
one wing labelled, and flight06's "hidden" frames (the crashed plane is still
on the floor, so they aren't truly empty). flight01 is the plane sitting still
for 392 frames, so only every 10th frame is used.

The split is by flight (neighbouring frames are near-duplicates): for each
flight in --holdout there is a fold that trains on all the other flights and
tests on that one. Files:
  results/yolo/data/images/<flight>/*.jpg, labels/<flight>/*.txt
  results/yolo/data/crops.csv           every crop: flight, frame, kind, box, plane size
  results/yolo/data/fold_<flight>/{train.txt, val.txt, data.yaml}
val.txt is a random 15% of the training crops (only for watching training;
the held-out flight is never used for training or choosing a model).
"""

import argparse
import csv
import random
import sys
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

from scoring import truth_from_label_csv, wing_truth_from_label_csv  # noqa: E402

FLIGHTS = ["flight01", "flight02", "flight06", "flight07", "flight08"]
STEP = {"flight01": 10}                 # use every Nth labelled frame
HIDDEN_UNRELIABLE = {"flight06"}        # "hidden" frames that still show the plane
POS_CROPS, MIN_WINDOW, MAX_CROP = 3, 80, 640


def window_size(plane_w):
    """Roughly the tracker's search window for a plane this wide (px)."""
    return max(MIN_WINDOW, 1.5 * plane_w + 20)


def place(cx, cy, size, W, H):
    """Square crop (x0, y0, x1, y1) of the given size centred near (cx, cy), inside the frame."""
    size = int(min(size, W, H))
    x0 = int(round(min(max(cx - size / 2, 0), W - size)))
    y0 = int(round(min(max(cy - size / 2, 0), H - size)))
    return x0, y0, x0 + size, y0 + size


def overlaps(crop, box, margin=10):
    x0, y0, x1, y1 = crop
    bx0, by0, bx1, by1 = box
    return not (bx1 + margin < x0 or bx0 - margin > x1 or by1 + margin < y0 or by0 - margin > y1)


def box_of(t):
    return (t["cx"] - t["w"] / 2, t["cy"] - t["h"] / 2, t["cx"] + t["w"] / 2, t["cy"] + t["h"] / 2)


def plan_flight(flight, rng, W, H):
    """List of crops to cut: dicts with frame, crop, kind, box (or None)."""
    rows = list(csv.DictReader(open(REPO / "labels" / f"{flight}.csv")))
    truth = wing_truth_from_label_csv(rows)
    wings = [truth_from_label_csv(rows, c) for c in ("wing_left", "wing_right")]
    step = STEP.get(flight, 1)
    out = []
    for f, t in sorted(truth.items()):
        if t == "hidden":
            if flight in HIDDEN_UNRELIABLE:
                continue
            for _ in range(2):
                s = rng.uniform(MIN_WINDOW, 400)
                out.append(dict(frame=f, crop=place(rng.uniform(0, W), rng.uniform(0, H), s, W, H),
                                kind="neg_hidden", box=None, plane_w=""))
            continue
        if "w" not in t or f % step:
            continue                                   # point label (no size), or thinned out
        box = box_of(t)
        base = window_size(t["w"])
        for _ in range(POS_CROPS):
            s = min(base * rng.uniform(1.0, 2.5), MAX_CROP)
            s = max(s, max(t["w"], t["h"]) * 1.2)
            ox, oy = rng.uniform(-0.25, 0.25) * s, rng.uniform(-0.25, 0.25) * s
            c = place(t["cx"] + ox, t["cy"] + oy, s, W, H)
            out.append(dict(frame=f, crop=c, kind="pos", box=box, plane_w=round(t["w"], 1),
                            wings=[box_of(w[f]) for w in wings]))
        # Below the plane: shadow on the floor, legs. Must not contain the plane.
        s = base * rng.uniform(1.0, 2.0)
        for k in (1.0, 1.5, 2.5):
            c = place(t["cx"] + rng.uniform(-0.3, 0.3) * s, t["cy"] + k * s, s, W, H)
            if not overlaps(c, box):
                out.append(dict(frame=f, crop=c, kind="neg_below", box=None, plane_w=""))
                break
        for _ in range(10):                            # anywhere else
            s = rng.uniform(MIN_WINDOW, 400)
            c = place(rng.uniform(0, W), rng.uniform(0, H), s, W, H)
            if not overlaps(c, box):
                out.append(dict(frame=f, crop=c, kind="neg_random", box=None, plane_w=""))
                break
    return out


def plan_empty(rng, W, H, every=4, bottom_margin=250):
    out = []
    for f in range(0, 132, every):
        for _ in range(2):
            s = rng.uniform(MIN_WINDOW, 400)
            c = place(rng.uniform(0, W), rng.uniform(0, H - bottom_margin - s / 2), s, W, H)
            if c[3] <= H - bottom_margin:
                out.append(dict(frame=f, crop=c, kind="neg_empty", box=None, plane_w=""))
    return out


def yolo_line(cls, box, crop):
    """A YOLO label line for box (x0, y0, x1, y1) clipped to crop, or None if outside it."""
    x0, y0, x1, y1 = crop
    s = x1 - x0
    bx0, by0 = max(box[0], x0), max(box[1], y0)
    bx1, by1 = min(box[2], x1), min(box[3], y1)
    if bx1 <= bx0 or by1 <= by0:
        return None
    return (f"{cls} {((bx0 + bx1) / 2 - x0) / s:.6f} {((by0 + by1) / 2 - y0) / s:.6f} "
            f"{(bx1 - bx0) / s:.6f} {(by1 - by0) / s:.6f}")


def write_label(p, lab_dir, wings):
    boxes = p.get("wings", []) if wings else [p["box"]] if p["box"] else []
    lines = [ln for ln in (yolo_line(i if wings else 0, b, p["crop"])
                           for i, b in enumerate(boxes)) if ln]
    (lab_dir / f"{p['file']}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


def cut(video, plan, img_dir, lab_dir, name, wings=False, images_from=None):
    """Read the video once, write every planned crop and its label file.
    wings: label each wing (classes 0 left, 1 right) instead of the plane.
    images_from: an earlier dataset made with the same seed; its crop images
    are hard-linked instead of cutting them again (no video needed)."""
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    by_frame = {}
    for i, p in enumerate(plan):
        p["file"] = f"{name}_{p['frame']:04d}_{i:05d}"
        by_frame.setdefault(p["frame"], []).append(p)
    if images_from is not None:
        for p in plan:
            src = (images_from / "images" / name / f"{p['file']}.jpg").resolve()
            dst = img_dir / f"{p['file']}.jpg"
            if not dst.exists():
                dst.hardlink_to(src)    # not a symlink: ultralytics follows those to the old labels
            write_label(p, lab_dir, wings)
        return
    cap = cv2.VideoCapture(str(video))
    f = 0
    last = max(by_frame) if by_frame else -1
    while f <= last:
        ok, frame = cap.read()
        if not ok:
            break
        for p in by_frame.get(f, []):
            x0, y0, x1, y1 = p["crop"]
            cv2.imwrite(str(img_dir / f"{p['file']}.jpg"), frame[y0:y1, x0:x1],
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            write_label(p, lab_dir, wings)
        f += 1
    cap.release()


def main():
    p = argparse.ArgumentParser(description="Export the labelled flights as a YOLO dataset.")
    p.add_argument("--out", default=None, help="default results/yolo/data (or data_wings)")
    p.add_argument("--data", default=REPO / "data")
    p.add_argument("--holdout", nargs="+", default=FLIGHTS, help="one fold per flight listed")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wings", action="store_true", help="two classes: left wing, right wing")
    p.add_argument("--images-from", default=None,
                   help="reuse the crop images of this earlier dataset (same seed; checked "
                        "against its crops.csv) instead of reading the videos")
    a = p.parse_args()
    out = Path(a.out or REPO / "results" / "yolo" / ("data_wings" if a.wings else "data"))
    data = Path(a.data)
    rng = random.Random(a.seed)
    W, H = 2304, 1296

    files = {}                       # source name -> list of image paths
    rows = []
    sources = [(fl, plan_flight(fl, rng, W, H)) for fl in FLIGHTS] + [("empty01", plan_empty(rng, W, H))]
    images_from = Path(a.images_from) if a.images_from else None
    for name, plan in sources:
        cut(data / f"{name}.mp4", plan, out / "images" / name, out / "labels" / name, name, a.wings,
            images_from)
        files[name] = [str((out / "images" / name / f"{q['file']}.jpg").resolve()) for q in plan]
        for q in plan:
            rows.append([name, q["frame"], q["kind"], *q["crop"], q["plane_w"], q["file"]])
        kinds = {}
        for q in plan:
            kinds[q["kind"]] = kinds.get(q["kind"], 0) + 1
        print(f"{name}: {len(plan)} crops {kinds}")

    with open(out / "crops.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "frame", "kind", "x0", "y0", "x1", "y1", "plane_w", "file"])
        w.writerows(rows)
    if images_from is not None and (out / "crops.csv").read_text() != (images_from / "crops.csv").read_text():
        sys.exit(f"crops differ from {images_from}/crops.csv: its images can't be reused")

    for hold in a.holdout:
        train = [f for name, fs in files.items() if name != hold for f in fs]
        rng.shuffle(train)
        n_val = len(train) * 15 // 100
        d = out / f"fold_{hold}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "train.txt").write_text("\n".join(train[n_val:]) + "\n")
        (d / "val.txt").write_text("\n".join(train[:n_val]) + "\n")
        (d / "test.txt").write_text("\n".join(files[hold]) + "\n")
        (d / "data.yaml").write_text(
            f"path: {d.resolve().as_posix()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\n"
            + ("names:\n  0: wing_left\n  1: wing_right\n" if a.wings else "names:\n  0: plane\n"))
        print(f"fold {hold}: train {len(train) - n_val}, val {n_val}, test {len(files[hold])}")


if __name__ == "__main__":
    main()
