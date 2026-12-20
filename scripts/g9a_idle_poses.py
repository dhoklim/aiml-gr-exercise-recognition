"""g9a (course env): real non-exercise poses for g9, taken from 1 fps everyday videos.
A run = 10 consecutive frames (10 s at 1 fps) with a person in at least 8; missing ones interpolated, then linear
interpolation to 30 fps. The poses are real, the motion between them is smoother than real.
List file: one video path per line. Output: idle.npz (poses, offsets, vid)."""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
RUN, NEED, TRIES, KEEP = 10, 8, 12, 2


def work(path):
    import cv2
    import mediapipe as mp
    from g_common import fill_missing
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n < RUN + 20 or not 0.9 < cap.get(cv2.CAP_PROP_FPS) < 1.1:
        return path, []
    rng, out = np.random.default_rng(sum(os.path.basename(path).encode())), []
    with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2, min_detection_confidence=0.5) as m:
        for s in rng.permutation(np.arange(10, n - RUN - 5, RUN))[:TRIES]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(s))
            P, D = np.zeros((RUN, 33, 3), np.float32), np.zeros(RUN, bool)
            for k in range(RUN):
                ok, fr = cap.read()
                r = m.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).pose_world_landmarks if ok else None
                if r:
                    P[k], D[k] = [[q.x, -q.y, q.z] for q in r.landmark], True
                if k + 1 - D[:k + 1].sum() > RUN - NEED:
                    break
            if D.sum() >= NEED:
                P = fill_missing(P, D).reshape(RUN, -1)
                t = np.arange((RUN - 1) * 30 + 1) / 30.0
                out.append(np.stack([np.interp(t, np.arange(RUN), P[:, j]) for j in range(99)], 1).reshape(-1, 33, 3).astype(np.float32))
            if len(out) == KEEP:
                break
    return path, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from g_common import Log
    os.makedirs(a.out, exist_ok=True)
    log = Log(os.path.join(a.out, "g9a.log"))
    paths = [p.strip() for p in open(a.list, encoding="utf-8") if p.strip()]
    log("START", f"g9a idle poses from {len(paths)} videos, {a.workers} workers")
    poses, vid = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (p, o) in enumerate(ex.map(work, paths)):
            poses += o
            vid += [os.path.basename(p)] * len(o)
            if (i + 1) % 20 == 0:
                log("PROG", f"{i + 1}/{len(paths)} videos  {len(poses)} runs")
    if not poses:
        log("STOP", "no run found")
        return 2
    np.savez(os.path.join(a.out, "idle.npz"), poses=np.concatenate(poses), vid=np.array(vid),
             offsets=np.concatenate([[0], np.cumsum([len(p) for p in poses])]))
    log("DONE", f"{len(poses)} runs from {len(set(vid))} videos")
    return 0


if __name__ == "__main__":
    sys.exit(main())
