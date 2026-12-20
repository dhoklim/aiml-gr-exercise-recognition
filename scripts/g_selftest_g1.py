"""Selftest for g1 (MediaPipe extraction). Run in the course env:
python -u scripts/g_selftest_g1.py --out <empty test folder> --videos <file1.mp4> [<file2.mp4> ...]
Each given video becomes its own class; one synthetic no-person video is added.
"""
import argparse
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PASS, FAIL = [], []


def check(name, ok, info=""):
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info}", flush=True)


def run(args):
    r = subprocess.run([sys.executable, "-u", os.path.join(HERE, "g1_extract_keypoints.py")] + args,
                       capture_output=True, text=True)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("[")]
    return r.returncode, (lines[-1] if lines else r.stderr[-300:]), r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--videos", nargs="+", required=True)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if os.path.exists(out) and os.listdir(out):
        print(f"[STOP ] test folder is not empty: {out}")
        return 2
    vids = os.path.join(out, "videos")
    for i, v in enumerate(a.videos):
        os.makedirs(os.path.join(vids, f"cls{i}"))
        shutil.copy(v, os.path.join(vids, f"cls{i}", f"clip{i}.mp4"))
    import cv2
    os.makedirs(os.path.join(vids, "empty"))
    w = cv2.VideoWriter(os.path.join(vids, "empty", "noise.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    rng = np.random.default_rng(0)
    for _ in range(60):
        w.write(rng.integers(0, 40, (240, 320, 3), dtype=np.uint8))
    w.release()
    kp = os.path.join(out, "kp")

    rc, last, _ = run(["--videos", os.path.join(out, "nope"), "--out", kp])
    check("g1 stops on a missing input", rc == 2 and last.startswith("[STOP ]"), last)
    rc, last, _ = run(["--videos", vids, "--list", "x.csv", "--out", kp])
    check("g1 stops with both --videos and --list", rc == 2 and last.startswith("[STOP ]"), last)
    rc, last, _ = run(["--videos", vids, "--out", kp, "--min_free_gb", "100000"])
    check("g1 stops below the disk floor", rc == 2 and last.startswith("[STOP ]"), last)
    open(os.path.join(kp, "g1.lock"), "w").close()
    rc, last, _ = run(["--videos", vids, "--out", kp])
    check("g1 stops when the lock exists", rc == 2 and last.startswith("[STOP ]"), last)
    os.remove(os.path.join(kp, "g1.lock"))

    rc, last, so = run(["--videos", vids, "--out", kp, "--probe_frames", "30"])
    print("\n".join(ln for ln in so.splitlines() if ln[:7] in ("[PROBE]", "[SETUP]", "[PROG ]", "[WARN ]")))
    check("g1 runs with a worker probe", rc == 0 and last.startswith("[DONE ]") and "[PROBE]" in so, last)
    check("g1 log lines within 160 chars", all(len(ln) <= 160 for ln in so.splitlines()))
    det_rates = []
    for i, v in enumerate(a.videos):
        f = os.path.join(kp, f"cls{i}", f"clip{i}.npz")
        z = np.load(f, allow_pickle=False)
        cap = cv2.VideoCapture(v)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        ok = z["pose"].shape[1:] == (33, 3) and abs(len(z["pose"]) - n) <= 2 and len(z["detected"]) == len(z["pose"])
        ok &= str(z["src"]) == f"clip{i}.mp4"  # no local absolute path stored
        det_rates.append(float(z["detected"].mean()))
        check(f"g1 file {i}: one row per frame, 33x3, relative src", bool(ok), f"T={len(z['pose'])} frames={n}")
    check("g1 finds people in the course videos", min(det_rates) > 0.5, str([round(x, 3) for x in det_rates]))
    ze = np.load(os.path.join(kp, "empty", "noise.npz"))
    check("g1 marks no-person frames", len(ze["detected"]) == 60 and not ze["detected"].any())
    rc, last, _ = run(["--videos", vids, "--out", kp, "--workers", "2"])
    check("g1 second run resumes (nothing to do)", rc == 0 and "nothing to do" in last, last)

    print(f"[DONE ] g1 selftest pass {len(PASS)} fail {len(FAIL)}" if not FAIL else
          f"[FAIL ] g1 selftest pass {len(PASS)} fail {len(FAIL)}: {', '.join(FAIL)}")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
