"""Score a pi/fly.py (or live_track.py --video) log against a flight's labels.

    python3 tools/score_fly_log.py results/fly_123456.csv --flight flight08

The log must come from a replay of that flight (--video data/flight08.mp4),
so its frame numbers match the labels. Prints on-plane %, wrong frames and
mean error, as tools/run_tracker.py does.
"""

import argparse
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

from scoring import score, wing_truth_from_label_csv  # noqa: E402


def score_log(path, flight):
    truth = wing_truth_from_label_csv(list(csv.DictReader(open(REPO / "labels" / f"{flight}.csv"))))
    rows = list(csv.DictReader(open(path)))
    pos = {int(r["frame"]): (float(r["x"]), float(r["y"])) if r["x"] else None for r in rows}
    return score(pos, {k: v for k, v in truth.items() if k in pos})


def main():
    p = argparse.ArgumentParser(description="Score a fly.py replay log against the labels.")
    p.add_argument("logs", nargs="+")
    p.add_argument("--flight", default="flight08")
    a = p.parse_args()
    for f in a.logs:
        s = score_log(f, a.flight)
        print(f"{f}: on plane {100 * s['hit_rate']:.1f}%, wrong {s['wrong_place']}, "
              f"err {s['mean_err']:.1f} px")


if __name__ == "__main__":
    main()
