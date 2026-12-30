"""Try combinations of tracker settings on labelled flights; rank them.

Usage:
    python tools/tune_tracker.py data/flight02.mp4 [data/flight07.mp4 ...]

Each combination runs the tracker over every given flight and is scored
against labels/<video>.csv: % of labelled-visible frames where the tracker
was on the plane, frames where it was confidently somewhere else ("wrong"),
and mean position error. Results are printed best first. Nothing is saved:
copy the settings you like into the "tracker" section of
config/detector.json.

Tune on some flights and check on others - settings that only suit the
flights they were tuned on won't hold up at the venue.
"""

import argparse
import copy
import csv
import itertools
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

sys.path.insert(0, str(REPO / "tools"))
from run_tracker import run  # noqa: E402
from scoring import score, truth_from_label_csv, wing_truth_from_label_csv  # noqa: E402
from vision.detector import load_config  # noqa: E402
from vision.tracker import tracker_config  # noqa: E402

GRID = {
    "accel_px": [300.0, 600.0, 1200.0],
    "motion_pos_px": [4.0, 6.0, 10.0],
    "gate": [9.21, 16.0],
    "max_coast": [10, 20],
}


def main():
    p = argparse.ArgumentParser(description="Grid-search tracker settings on labelled flights.")
    p.add_argument("videos", nargs="+")
    p.add_argument("--config", default=REPO / "config" / "detector.json")
    a = p.parse_args()

    base = load_config(a.config)
    wings = base["plane_mode"] == "wings"
    truths = {}
    for v in a.videos:
        rows = list(csv.DictReader(open(REPO / "labels" / f"{Path(v).stem}.csv")))
        truths[v] = wing_truth_from_label_csv(rows) if wings else truth_from_label_csv(rows)

    keys = list(GRID)
    results = []
    combos = list(itertools.product(*GRID.values()))
    for n, values in enumerate(combos, 1):
        cfg = copy.deepcopy(base)
        cfg["tracker"] = {**tracker_config(base), **dict(zip(keys, values))}
        hits = frames = wrong = 0
        err_sum = 0.0
        for v in a.videos:
            states = run(v, cfg, quiet=True)
            pos = {f: (s.x, s.y) if s.status != "searching" else None for f, s in states.items()}
            sc = score(pos, truths[v])
            frames += sc["frames"]
            hits += round(sc["hit_rate"] * sc["frames"])
            wrong += sc["wrong_place"]
            if sc["mean_err"] is not None:
                err_sum += sc["mean_err"] * round(sc["hit_rate"] * sc["frames"])
        results.append((hits / frames, -wrong, -(err_sum / max(hits, 1)), dict(zip(keys, values))))
        print(f"\r{n}/{len(combos)} tried", end="", flush=True)
    print()

    results.sort(key=lambda r: r[:3], reverse=True)
    print(f"{'on plane':>8} {'wrong':>6} {'err px':>7}  settings")
    for rate, neg_wrong, neg_err, s in results[:10]:
        print(f"{100 * rate:7.1f}% {-neg_wrong:6d} {-neg_err:7.1f}  {s}")
    cur = tracker_config(base)
    print("\ncurrent:", {k: cur[k] for k in keys})


if __name__ == "__main__":
    main()
