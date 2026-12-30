"""Retrain the plane checker (vision/verifier.py) with new clips.

The checker is trained on crops of the colour detector's own candidates
(TUNING_LOG 3.11): a candidate near the plane is a "plane" crop, any other is
"not_plane". New clips come with a JSON file saying where the plane is - for
clips of the plane parked or held still, one position per clip:

    {"spot01": [1148, 688], "spot02": null, ...}      (null = clip skipped)

or, for a moving plane, one position per frame (x, y and optionally the
plane's width in px; null = plane not in view, so every candidate is
not_plane; frames not listed are not used; keys starting with "_" are notes):

    {"fly_182024": {"141": [1164, 102, 451], "144": [1200, 178, 297], ...},
     "manual01": {"0": null, "467": [1162, 10, 113], ...}}

Clips are looked up in --videos (default: the JSON file's folder); if a folder
<clip>_frames/ of full-size NNNNNN.jpg frames is there (pi/fly.py
--save-frames), those are used instead of the (half-size) video.
--force-plane also cuts a crop centred on the given position and width in
every frame (banked planes whose wings the colour pairing misses).

1. Cut crops from the clips (several colour files, so the candidates vary):
    python tools/checker_train.py crops data/venue_16nov/plane_positions.json \\
        --out results/verifier/crops_venue16
    python tools/checker_train.py crops results/verifier/venue16_flying_positions.json \\
        --videos data/venue_16nov/flights data/venue_16nov/manual --every 1 --dark --max-plane 600 \\
        --max-not 600 --force-plane --random-not 1 --out results/verifier/crops_venue16_flying

2. Build a dataset folder: the old training set plus the new crops, holding
   some clips back for testing (--hold):
    python tools/checker_train.py build --base results/verifier/ds_held2 \\
        --crops results/verifier/crops_venue16 --hold spot03,spot06,spot09 \\
        --out results/verifier/ds_held3

3. Train (laptop GPU, a few minutes) and export to ONNX:
    python tools/checker_train.py train results/verifier/ds_held3 --name held3

4. Test a model on folders of plane / not_plane crops:
    python tools/checker_train.py test results/verifier/models/plane_checker.onnx \\
        results/verifier/ds_held3/test_new results/verifier/ds_held2/test

Then compile for the Hailo with tools/hailo_export_checker.py. Needs
ultralytics (laptop venv); the Pi needs none of this.
"""

import argparse
import copy
import json
import os
import random
import shutil
import sys
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from vision.detector import Detector, load_config  # noqa: E402
from vision.verifier import candidate_crop  # noqa: E402

CONFIGS = ["config/detector_daylight.json", "config/detector_daylight2.json",
           "config/detector_lowlight.json", "config/detector_artificial.json"]


def loose(cfg):
    """A colour file with duller colours allowed: more not-plane candidates (people, posters, floor)."""
    c = copy.deepcopy(cfg)
    for s in ("wing_left", "wing_right"):
        col = c[s]["colour"]
        col["s_lo"], col["v_lo"] = int(col["s_lo"] * 0.6), int(col["v_lo"] * 0.6)
    return c


def dark(cfg):
    """The lamp-light file made to see dim wings too (evening, plane high up in the shade, 16 Nov:
    pink brightness ~55-80): more plane and not-plane candidates in dark scenes."""
    c = copy.deepcopy(cfg)
    c["wing_left"]["colour"].update(s_lo=50, v_lo=40)
    c["wing_right"]["colour"].update(h_lo=40, h_hi=95, s_lo=50, v_lo=35)
    c["wings"].update(sep_ratio_hi=2.5, max_area_ratio=15, max_roll_deg=90)
    return c


def load_positions(path):
    """{clip: [x, y] | None | {frame: [x, y(, w)] | None}} from the JSON file ("_..." keys are notes)."""
    return {k: v for k, v in json.loads(Path(path).read_text()).items() if not k.startswith("_")}


SKIP = "skip"


def plane_at(entry, frame):
    """Where the plane is in this frame: (x, y, w or None), None = not in view, SKIP = frame not used."""
    if isinstance(entry, dict):
        if str(frame) not in entry:
            return SKIP
        xy = entry[str(frame)]
        if xy is None:
            return None
    else:
        xy = entry
    return float(xy[0]), float(xy[1]), (float(xy[2]) if len(xy) > 2 and xy[2] is not None else None)


def clip_frames(dirs, clip, wanted=None):
    """(frame number, image) of a clip: full-size <clip>_frames/NNNNNN.jpg if there, else the video.
    wanted: set of frame numbers to decode (None = all)."""
    for d in dirs:
        folder = Path(d) / f"{clip}_frames"
        if folder.is_dir():
            for p in sorted(folder.glob("*.jpg")):
                if p.stem.isdigit() and (wanted is None or int(p.stem) in wanted):
                    yield int(p.stem), cv2.imread(str(p))
            return
    for d in dirs:
        video = Path(d) / f"{clip}.mp4"
        if video.exists():
            cap, f = cv2.VideoCapture(str(video)), 0
            last = max(wanted) if wanted else None
            while cap.grab():
                if last is not None and f > last:
                    break
                if wanted is None or f in wanted:
                    ok, img = cap.retrieve()
                    if ok:
                        yield f, img
                f += 1
            return
    raise SystemExit(f"no video or frames folder for {clip} in {dirs}")


def cmd_crops(a):
    missing = [c for c in (getattr(a, "configs", None) or []) if not (REPO / c).exists()]
    if missing:
        raise SystemExit(f"--configs: no such file: {', '.join(missing)}")
    pos = load_positions(a.positions)
    dirs = a.videos or [Path(a.positions).parent]
    configs = getattr(a, "configs", None) or CONFIGS       # another plane's colours: --configs config/detector_pinkblue.json
    dets = [Detector(load_config(REPO / c)) for c in configs if (REPO / c).exists()]
    dets += [Detector(loose(load_config(REPO / configs[-1])))]
    if a.dark:
        dets += [Detector(dark(load_config(REPO / configs[-1])))]
    rng = random.Random(0)
    for clip, entry in pos.items():
        if entry is None:
            continue
        wanted = None
        if isinstance(entry, dict):
            wanted = {int(f) for f in entry if int(f) % a.every == 0}
        kept, same = {"plane": 0, "not_plane": 0}, {}
        for c in kept:
            (Path(a.out) / clip / c).mkdir(parents=True, exist_ok=True)
        for f, img in clip_frames(dirs, clip, wanted):
            if f % a.every:
                continue
            at = plane_at(entry, f)
            if at is SKIP:
                continue
            pw = (at[2] or 0) if at else 0
            tol_x, tol_y = max(a.tol_x, 0.5 * pw), max(a.tol_y, 0.35 * pw)
            for k, det in enumerate(dets):
                for j, d in enumerate(det.detect(img, find_target=False, learn=False).plane_colour[:a.per_frame]):
                    near = at is not None and abs(d.cx - at[0]) < tol_x and abs(d.cy - at[1]) < tol_y \
                        and (not pw or 0.25 * pw <= d.w <= 3 * pw)
                    cls = "plane" if near else "not_plane"
                    if kept[cls] >= (a.max_plane if near else a.max_not):
                        continue
                    if not near and wanted is not None:
                        if at is not None and abs(d.cx - at[0]) < 2 * tol_x and abs(d.cy - at[1]) < 2 * tol_y:
                            continue    # moving plane, candidate half on it (e.g. one wing + something): neither
                        cell = (int(d.cx // 80), int(d.cy // 80), int(d.w // 80))
                        same[cell] = same.get(cell, 0) + 1
                        if same[cell] > 2:
                            continue    # scenery seen in every frame: a few crops are enough
                    cv2.imwrite(str(Path(a.out) / clip / cls / f"{clip}_{f:05d}_{k}{j}.jpg"),
                                candidate_crop(img, d.cx, d.cy, d.w, a.imgsz))
                    kept[cls] += 1
            if a.force_plane and at is not None and at[2] and kept["plane"] < a.max_plane:
                cv2.imwrite(str(Path(a.out) / clip / "plane" / f"{clip}_{f:05d}_f.jpg"),
                            candidate_crop(img, at[0], at[1], at[2], a.imgsz))
                kept["plane"] += 1
            # Random crops of the rest of the scene (floor, pillars, posters, people):
            # a new place with few pink/green things gives too few not-plane
            # candidates, and the checker could learn "this hall = plane".
            for j in range(a.random_not):
                w = rng.uniform(30, 300)
                x, y = rng.uniform(0, img.shape[1]), rng.uniform(img.shape[0] * a.random_y[0], img.shape[0] * a.random_y[1])
                if at is not None and abs(x - at[0]) < 250 + w + 2 * pw and abs(y - at[1]) < 150 + w + 2 * pw:
                    continue
                cv2.imwrite(str(Path(a.out) / clip / "not_plane" / f"{clip}_{f:05d}_r{j}.jpg"),
                            candidate_crop(img, x, y, w, a.imgsz))
                kept["not_plane"] += 1
        print(f"{clip}: {kept['plane']} plane, {kept['not_plane']} not plane crops")


def _link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        os.symlink(os.path.abspath(src), dst)


def cmd_build(a):
    out, base = Path(a.out), Path(a.base)
    hold = set(filter(None, a.hold.split(",")))
    if out.exists():
        shutil.rmtree(out)
    n = {}
    for split in ("train", "val"):
        for cls in ("plane", "not_plane"):
            for p in (base / split / cls).glob("*.jpg"):
                _link(p, out / split / cls / p.name)
    for clip_dir in sorted(Path(a.crops).iterdir()):
        for cls in ("plane", "not_plane"):
            for p in (clip_dir / cls).glob("*.jpg"):
                splits = ["test_new"] if clip_dir.name in hold else ["train", "val"]
                for s in splits:
                    _link(p, out / s / cls / p.name)
                    n[(s, cls)] = n.get((s, cls), 0) + 1
    print(f"wrote {out}: new crops", {f"{s}/{c}": v for (s, c), v in sorted(n.items())})


def cmd_train(a):
    from ultralytics import YOLO
    res = Path(a.results).resolve()
    dst = res / "models" / f"{a.name}.pt"
    if dst.exists():
        raise SystemExit(f"{dst} exists; pick another --name")
    model = YOLO(str(res / "yolo11n-cls.pt"))
    # Same settings as the model in use (TUNING_LOG 3.11): no left-right flip
    # (pink is the left wing), small colour changes, some rotation.
    model.train(data=str(Path(a.data).resolve()), epochs=a.epochs, imgsz=a.imgsz, batch=128, device=0,
                degrees=20, fliplr=0.0, hsv_h=0.01, hsv_s=0.3, hsv_v=0.4, seed=a.seed, deterministic=True,
                workers=2, plots=False, project=str(res / "ultra_runs"), name=a.name,
                exist_ok=True, verbose=False)
    best = res / "ultra_runs" / a.name / "weights" / "best.pt"
    shutil.copy(best, dst)
    onnx = YOLO(str(dst)).export(format="onnx", imgsz=a.imgsz, simplify=True, opset=12)
    print("model:", dst, "onnx:", onnx)


def cmd_test(a):
    from vision.verifier import PlaneVerifier
    v = PlaneVerifier(a.model)
    for folder in a.folders:
        for cls in ("plane", "not_plane"):
            files = sorted(Path(folder, cls).glob("*.jpg"))
            if not files:
                continue
            probs = [v.prob(cv2.imread(str(p)), a.imgsz / 2, a.imgsz / 2, a.imgsz / 2.6) for p in files]
            ok = sum((p >= 0.5) == (cls == "plane") for p in probs)
            what = "accepted" if cls == "plane" else "rejected"
            print(f"{folder}/{cls}: {what} {ok}/{len(files)} ({100 * ok / len(files):.1f}%)")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crops")
    c.add_argument("positions")
    c.add_argument("--out", required=True)
    c.add_argument("--videos", nargs="+", help="folders with the clips (default: the positions file's folder)")
    c.add_argument("--force-plane", action="store_true",
                   help="also a crop centred on each per-frame position with its width, as plane")
    c.add_argument("--configs", nargs="+", metavar="JSON",
                   help="colour files that propose candidates (default: the pink-green light files)")
    c.add_argument("--dark", action="store_true", help="also candidates from a dim-colour file (evening clips)")
    c.add_argument("--every", type=int, default=3, help="use every N-th frame")
    c.add_argument("--per-frame", type=int, default=3, help="candidates per frame and colour file")
    c.add_argument("--max-plane", type=int, default=120)
    c.add_argument("--max-not", type=int, default=150)
    c.add_argument("--random-not", type=int, default=0, metavar="N",
                   help="also N random crops of the scene per used frame, away from the plane, as not_plane")
    c.add_argument("--random-y", type=lambda t: [float(v) for v in t.split(",")], default=[0.15, 0.85],
                   metavar="LO,HI", help="height band of the random crops, as fractions of the picture height")
    c.add_argument("--tol-x", type=float, default=90)
    c.add_argument("--tol-y", type=float, default=50)
    c.add_argument("--imgsz", type=int, default=96)
    b = sub.add_parser("build")
    b.add_argument("--base", required=True, help="existing dataset (train/val/<class>)")
    b.add_argument("--crops", required=True)
    b.add_argument("--hold", default="", help="clips kept out of training, for test_new")
    b.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("data")
    t.add_argument("--name", required=True)
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--imgsz", type=int, default=96)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--results", default=str(REPO / "results/verifier"),
                   help="folder with yolo11n-cls.pt; ultra_runs/ and models/<name>.pt go there")
    e = sub.add_parser("test")
    e.add_argument("model")
    e.add_argument("folders", nargs="+")
    e.add_argument("--imgsz", type=int, default=96)
    a = p.parse_args()
    {"crops": cmd_crops, "build": cmd_build, "train": cmd_train, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
