"""Watch the Pi camera live on the laptop.

On the Pi, start the stream (it waits for one viewer, and stops when the
viewer disconnects, so run it again each time):
    rpicam-vid -t 0 -n --width 1280 --height 720 --framerate 30 --codec libav --libav-format mpegts -o "tcp://0.0.0.0:8888?listen=1"

Then on the laptop:
    python tools/view_stream.py [--host pi5-address] [--port 8888]

Keys: q or Esc to quit, s to save a snapshot (snapshot_<time>.png).
"""

import argparse
import time

import cv2


def main():
    p = argparse.ArgumentParser(description="Show the Pi camera stream.")
    p.add_argument("--host", default="203.0.113.73", help="Pi address (default: its Tailscale IP)")
    p.add_argument("--port", type=int, default=8888)
    a = p.parse_args()

    url = f"tcp://{a.host}:{a.port}"
    print(f"Connecting to {url} ...")
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise SystemExit("Couldn't connect. Is the rpicam-vid stream command running on the Pi?")

    win = "Pi camera"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    t_last, fps = time.perf_counter(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Stream ended.")
            break
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6)
        t_last = now
        cv2.putText(frame, f"{fps:4.1f} fps", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow(win, frame)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if k == ord("s"):
            name = time.strftime("snapshot_%H%M%S.png")
            cv2.imwrite(name, frame)
            print(f"Saved {name}")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
