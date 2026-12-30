"""pi_view.py's send mode -> ~/recordings/target.txt -> fly.py --target-px saved."""

import os
import stat
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pi"))
sys.path.insert(0, str(REPO / "tools"))

import target  # noqa: E402


def fake_ssh(tmp_path, fail=False):
    """An 'ssh' that drops the -o options and the host and runs the command
    with bash, with HOME = tmp_path/home (the 'Pi')."""
    home = tmp_path / "home"
    home.mkdir()
    exe = tmp_path / "ssh"
    exe.write_text(f"""#!{sys.executable}
import os, subprocess, sys
args = sys.argv[1:]
while args and args[0] == "-o":
    args = args[2:]
if {fail!r}:
    sys.stderr.write("ssh: connect to host pi5: No route to host\\n"); sys.exit(255)
host, cmd = args[0], args[1]
sys.exit(subprocess.run(["bash", "-c", cmd], env={{**os.environ, "HOME": {str(home)!r}}}).returncode)
""")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return (str(exe),), home


def test_resolve():
    assert target.resolve(None, "/nowhere") is None
    assert target.resolve("984,638", "/nowhere") == "984,638"
    with pytest.raises(SystemExit, match="no .*target.txt"):
        target.resolve("saved", "/nowhere")


def test_resolve_saved(tmp_path):
    (tmp_path / "target.txt").write_text("984,638\n")
    assert target.resolve("saved", tmp_path) == "984,638"
    assert target.resolve(" Saved ", tmp_path) == "984,638"
    (tmp_path / "target.txt").write_text("rubbish")
    with pytest.raises(SystemExit, match="x,y"):
        target.resolve("saved", tmp_path)


def test_send_and_read_back(tmp_path):
    pytest.importorskip("cv2")
    import pi_view
    ssh, home = fake_ssh(tmp_path)
    assert pi_view.read_target("pi5", ssh) is None
    assert pi_view.send_target("pi5", (984.4, 637.6), ssh) == "984,638"
    assert (home / "recordings" / "target.txt").read_text().strip() == "984,638"
    assert pi_view.read_target("pi5", ssh) == (984.0, 638.0)
    # and fly.py's side reads the same file
    assert target.resolve("saved", home / "recordings") == "984,638"


def test_sender_background(tmp_path):
    pytest.importorskip("cv2")
    import numpy as np
    import pi_view
    ssh, home = fake_ssh(tmp_path)
    s = pi_view.TargetSender("pi5", ssh)
    for xy in [(100, 100), (200, 200), (1060, 682)]:     # quick clicks: the newest wins
        s.send(xy)
    t0 = time.monotonic()
    while (s.busy or s.state == "sending") and time.monotonic() - t0 < 10:
        time.sleep(0.02)
    assert s.state == "saved" and s.xy == (1060, 682)
    assert (home / "recordings" / "target.txt").read_text().strip() == "1060,682"
    img = np.zeros((648, 1152, 3), np.uint8)
    s.draw(img, 0.5)
    pi_view.draw_mode(img, True)
    assert img[341, 530 + 14].any()      # the ring around (530, 341)


def test_sender_failure(tmp_path):
    pytest.importorskip("cv2")
    import pi_view
    ssh, _ = fake_ssh(tmp_path, fail=True)
    s = pi_view.TargetSender("pi5", ssh)
    s.send((10, 10))
    t0 = time.monotonic()
    while s.busy and time.monotonic() - t0 < 10:
        time.sleep(0.02)
    assert s.state == "failed" and "No route" in s.msg


def test_fly_target_px_saved(tmp_path, monkeypatch):
    """fly.py resolves --target-px saved right after parsing (a replay of a clip
    that doesn't exist stops later, after the target line is printed)."""
    pytest.importorskip("vision.detector")
    import subprocess
    (tmp_path / "target.txt").write_text("984,638")
    r = subprocess.run([sys.executable, str(REPO / "pi/fly.py"), "--target-px", "saved",
                        "--recordings", str(tmp_path), "--video", str(tmp_path / "none.mp4")],
                       capture_output=True, text=True, timeout=120, cwd=REPO,
                       env={**os.environ, "OMP_NUM_THREADS": "2"})
    assert f"Target from {tmp_path / 'target.txt'}: 984,638" in r.stdout
    os.remove(tmp_path / "target.txt")
    r = subprocess.run([sys.executable, str(REPO / "pi/fly.py"), "--target-px", "saved",
                        "--recordings", str(tmp_path), "--video", str(tmp_path / "none.mp4")],
                       capture_output=True, text=True, timeout=120, cwd=REPO)
    assert r.returncode != 0 and "--target-px saved: no" in r.stderr
