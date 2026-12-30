"""The target point saved on the Pi by tools/pi_view.py's send mode.

pi_view.py (key t, or --send) writes the clicked point, in full-size camera
pixels, to <recordings>/target.txt as "x,y". fly.py and scene_check.py read it
with `--target-px saved`.
"""

from pathlib import Path

FILE = "target.txt"
SAVED = "saved"


def parse(text):
    """'x,y' -> (x, y) floats; ValueError if it isn't two numbers."""
    parts = [v.strip() for v in str(text).strip().split(",")]
    if len(parts) != 2:
        raise ValueError(f"target must be x,y, got {text!r}")
    return float(parts[0]), float(parts[1])


def resolve(value, recordings):
    """--target-px as given -> 'x,y' text (or None). 'saved' reads
    <recordings>/target.txt; SystemExit with a clear message if it is missing or bad."""
    if value is None or value.strip().lower() != SAVED:
        return value
    path = Path(recordings) / FILE
    if not path.exists():
        raise SystemExit(f"--target-px saved: no {path} (click the target in "
                         "tools/pi_view.py's send mode first).")
    text = path.read_text().strip()
    try:
        x, y = parse(text)
    except ValueError as e:
        raise SystemExit(f"--target-px saved: {path}: {e}")
    return f"{x:g},{y:g}"
