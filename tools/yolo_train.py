"""Train a small YOLO plane detector on each fold from tools/yolo_dataset.py.

    python tools/yolo_train.py                       # every fold, YOLO11n, 60 epochs
    python tools/yolo_train.py --folds flight07 --epochs 30
    python tools/yolo_train.py --wings --folds flight08 --epochs 40 --device 0   # wing pairs

Needs ultralytics + PyTorch (laptop only). Runs go to results/yolo/runs/fold_<flight>
(git-ignored); the model used afterwards is weights/last.pt - the last epoch,
not the "best" one, because "best" is picked on the validation crops and we
don't want any choice made by looking at data (the held-out flight is never
seen at all).

Settings: 320 px input (the crops are search windows, 80-640 px); no
left-right flips (that would swap the wing colours, which the model can
use); otherwise ultralytics' default augmentation.
"""

import argparse
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
YOLO_DIR = REPO / "results" / "yolo"


def main():
    p = argparse.ArgumentParser(description="Train YOLO on each fold.")
    p.add_argument("--folds", nargs="+",
                   default=["flight01", "flight02", "flight06", "flight07", "flight08"])
    p.add_argument("--model", default="yolo11n.pt", help="starting weights (COCO-pretrained)")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", default=None, help="e.g. 0 for the GPU, cpu")
    p.add_argument("--wings", action="store_true",
                   help="two-class wing dataset (results/yolo/data_wings); runs named wings_<flight>")
    p.add_argument("--degrees", type=float, default=0.0,
                   help="random rotation of training images, +-deg (0 = none, as before); runs get _rot<deg>")
    a = p.parse_args()
    dataset, prefix = ("data_wings", "wings_") if a.wings else ("data", "fold_")
    suffix = f"_rot{a.degrees:g}" if a.degrees else ""

    from ultralytics import YOLO
    YOLO_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(YOLO_DIR)                  # pretrained weights download here, not into the repo root
    for fold in a.folds:
        data = YOLO_DIR / dataset / f"fold_{fold}" / "data.yaml"
        model = YOLO(a.model)
        model.train(data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                    device=a.device, project=str(YOLO_DIR / "runs"), name=f"{prefix}{fold}{suffix}",
                    exist_ok=True, fliplr=0.0, degrees=a.degrees, seed=0, deterministic=True, workers=4,
                    plots=False, verbose=False)
        print(f"fold {fold}: {YOLO_DIR / 'runs' / f'{prefix}{fold}{suffix}' / 'weights' / 'last.pt'}")


if __name__ == "__main__":
    main()
