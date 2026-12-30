"""Compile the plane checker (vision/verifier.py) for the Hailo-8, calibrated on our crops.

    python tools/hailo_export_checker.py results/verifier/models/plane_checker.onnx \
        --crops results/verifier/crops --out results/verifier/models/plane_checker.hef

Needs x86_64 Linux and the venv with Hailo's Dataflow Compiler 3.33.0 (see README
"Learned detector"); the Pi needs none of this, only HailoRT. ultralytics' own
Hailo export is for detection models (it adds box filtering), so this calls the
DFC directly: translate the ONNX (stopping before the final softmax, which is
done on the Pi's CPU - two numbers), add a 0..255 -> 0..1 input scaling so the
board takes plain uint8 RGB crops, set the 8-bit ranges from our plane / not
plane crops (both classes, all three lightings), and compile.
"""

import argparse
import glob
import random
import time
from pathlib import Path

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser(description="Hailo-8 .hef of the plane checker, calibrated on our crops.")
    p.add_argument("onnx")
    p.add_argument("--crops", required=True, help="folder of <video>/<plane|not_plane>/*.jpg crops")
    p.add_argument("--out", required=True)
    p.add_argument("--imgsz", type=int, default=96)
    p.add_argument("--calib", type=int, default=1024, help="crops used to set the 8-bit ranges")
    p.add_argument("--arch", default="hailo8")
    p.add_argument("--opt-level", type=int, default=None,
                   help="DFC optimization_level (0-4); without a GPU the DFC drops to 0 unless set. "
                        "1 adds equalization + bias correction and runs on the CPU")
    p.add_argument("--all-calib", action="store_true",
                   help="set the 8-bit ranges from all --calib crops (the DFC uses only 64 by default)")
    a = p.parse_args()

    from hailo_sdk_client import ClientRunner

    files = glob.glob(f"{a.crops}/*/plane/*.jpg"), glob.glob(f"{a.crops}/*/not_plane/*.jpg")
    random.seed(0)
    n = a.calib // 2
    pick = random.sample(files[0], min(n, len(files[0]))) + random.sample(files[1], min(n, len(files[1])))
    calib = np.stack([cv2.cvtColor(cv2.resize(cv2.imread(f), (a.imgsz, a.imgsz)), cv2.COLOR_BGR2RGB)
                      for f in pick]).astype(np.float32)
    print(f"calibration: {len(pick)} crops ({min(n, len(files[0]))} plane)")

    t = time.time()
    runner = ClientRunner(hw_arch=a.arch)
    runner.translate_onnx_model(a.onnx, "plane_checker", start_node_names=["images"],
                                end_node_names=["/model.10/linear/Gemm"],
                                net_input_shapes={"images": [1, 3, a.imgsz, a.imgsz]})
    script = "normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])\n"
    if a.all_calib:
        script += f"model_optimization_config(calibration, calibset_size={len(pick)})\n"
    if a.opt_level is not None:
        script += f"model_optimization_flavor(optimization_level={a.opt_level}, compression_level=0)\n"
    runner.load_model_script(script)
    runner.optimize(calib)
    hef = runner.compile()
    Path(a.out).write_bytes(hef)
    print(f"wrote {a.out} ({len(hef) / 1e6:.1f} MB) in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
