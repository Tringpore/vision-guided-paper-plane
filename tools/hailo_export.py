"""Convert a YOLO .pt to a Hailo-8 .hef ourselves, calibrated on our plane crops.

    python tools/hailo_export.py results/yolo/platform_exp/exp.pt --out results/yolo/hailo_local/exp_a

Needs x86_64 Linux and a venv with Hailo's Dataflow Compiler 3.33.0 (Hailo-8;
the 5.x line is for Hailo-10/15) + ultralytics; see README "Learned detector".
The Pi needs none of this. The output folder (<name>_hailo_model: .hef,
metadata.yaml, nms_config.json) is what vision/learned.py takes as weights.

What it adds to ultralytics' own Hailo export (format="hailo"):
- calibration data = our crops (default results/yolo/hailo_calib/plane_calib,
  unzipped from hailo_calib_no_flight08.zip, so flight08 stays a fair test).
  Its data.yaml says "path: .", which ultralytics would read as its global
  datasets folder, so a copy with the full path is written next to it.
- the three score outputs get the fixed range 0..1 (they are sigmoids). On our
  crops the coarse-grid score output almost never fires, so the range measured
  from them is tiny and the 8-bit conversion fails ("Desired shift is 9.0, but
  op has only 8 data bits"). TUNING_LOG 3.10h.
Results so far: docs/TUNING_LOG.md 3.10h.
"""

import argparse
import shutil
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CALIB = REPO / "results" / "yolo" / "hailo_calib" / "plane_calib"

# The three score (class) outputs of a YOLOv8/YOLO11 detect head, as the DFC names them.
SCORE_LAYERS = ["conv54", "conv65", "conv80"]


def local_data_yaml(calib_dir):
    """Copy of calib_dir/data.yaml with its path made absolute."""
    src = calib_dir / "data.yaml"
    lines = [f"path: {calib_dir.resolve()}" if ln.startswith("path:") else ln
             for ln in src.read_text().splitlines()]
    dst = calib_dir / "data_local.yaml"
    dst.write_text("\n".join(lines) + "\n")
    return dst


def main():
    p = argparse.ArgumentParser(description="Hailo-8 export calibrated on our crops.")
    p.add_argument("weights", help=".pt to convert")
    p.add_argument("--out", required=True, help="folder for the export (git-ignored, under results/)")
    p.add_argument("--calib", default=str(CALIB), help="YOLO dataset folder with data.yaml")
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--arch", default="hailo8")
    args = p.parse_args()

    from hailo_sdk_client import ClientRunner
    from ultralytics import YOLO

    extra = f"quantization_param([{', '.join(SCORE_LAYERS)}], force_range_out=[0.0, 1.0])"
    orig = ClientRunner.load_model_script

    def with_extra(self, script, *a, **k):
        return orig(self, script + "\n" + extra, *a, **k)

    ClientRunner.load_model_script = with_extra

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    weights = out / Path(args.weights).name     # ultralytics writes the export next to the .pt
    if weights.resolve() != Path(args.weights).resolve():
        shutil.copy(args.weights, weights)
    data = local_data_yaml(Path(args.calib))
    t = time.time()
    folder = YOLO(str(weights)).export(format="hailo", name=args.arch, imgsz=args.imgsz, data=str(data))
    print(f"exported {folder} in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
