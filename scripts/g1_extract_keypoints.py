"""g1: MediaPipe 3D pose for many videos, in parallel, resumable.

Same MediaPipe settings and coordinates as the course p1 (pose_world_landmarks, model_complexity=2,
y flipped), with three differences: a fresh model per video (p1 shares one tracker across videos),
frames with no person are kept as a 'detected=False' row instead of being dropped, and the frame rate is stored.

Input : --videos ROOT laid out as ROOT/<class>/<video>   or   --list file.csv with columns path,label[,group]
Output: OUT/<class>/<video id>.npz with pose (T,33,3) float32, vis (T,33), detected (T,), fps, src, label, group
Run in the course env (python 3.9, mediapipe 0.10.21):  python -u scripts/g1_extract_keypoints.py --videos ... --out ...
"""
import argparse
import csv
import multiprocessing as mp_proc
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g_common import Log, RunLock, free_gb, fmt_time, short, save_json  # noqa: E402

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def safe_id(rel):
    stem = os.path.splitext(rel)[0]
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in stem.replace("\\", "/").replace("/", "__"))


def list_jobs(args):
    jobs = []
    if args.list:
        with open(args.list, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                p = row["path"]
                jobs.append({"path": p, "label": row["label"], "group": row.get("group", "") or "",
                             "rel": os.path.basename(p) if os.path.isabs(p) else p})
    else:
        root = args.videos
        for cls in sorted(os.listdir(root)):
            d = os.path.join(root, cls)
            if not os.path.isdir(d):
                continue
            for dirpath, _, files in os.walk(d):
                for fn in sorted(files):
                    if os.path.splitext(fn)[1].lower() in VIDEO_EXT:
                        p = os.path.join(dirpath, fn)
                        jobs.append({"path": p, "label": cls, "group": "",
                                     "rel": os.path.relpath(p, d)})
    for j in jobs:
        j["out"] = os.path.join(args.out, j["label"], safe_id(j["rel"]) + ".npz")
    return jobs


def extract(job, max_frames=0, max_side=0, complexity=2):
    """Returns (status, n_frames, n_detected, seconds). Writes the npz atomically."""
    import cv2
    import mediapipe as mp
    t0 = time.time()
    cap = cv2.VideoCapture(job["path"])
    if not cap.isOpened():
        return "open_failed", 0, 0, time.time() - t0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    poses, vis, det = [], [], []
    with mp.solutions.pose.Pose(static_image_mode=False, model_complexity=complexity, smooth_landmarks=True,
                                enable_segmentation=False, min_detection_confidence=0.5,
                                min_tracking_confidence=0.5) as model:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_side and max(frame.shape[:2]) > max_side:
                s = max_side / max(frame.shape[:2])
                frame = cv2.resize(frame, (int(frame.shape[1] * s), int(frame.shape[0] * s)),
                                   interpolation=cv2.INTER_AREA)
            res = model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                lm = res.pose_world_landmarks.landmark
                poses.append([[p.x, -p.y, p.z] for p in lm])  # y flipped as in p1
                vis.append([p.visibility for p in lm])
                det.append(True)
            else:
                poses.append(np.zeros((33, 3)))
                vis.append(np.zeros(33))
                det.append(False)
            if max_frames and len(det) >= max_frames:
                break
    cap.release()
    if max_frames:  # probe call: nothing written
        return "probe", len(det), int(sum(det)), time.time() - t0
    if not det:
        return "no_frames", 0, 0, time.time() - t0
    os.makedirs(os.path.dirname(job["out"]), exist_ok=True)
    tmp = job["out"] + ".tmp.npz"
    np.savez_compressed(tmp, pose=np.asarray(poses, np.float32), vis=np.asarray(vis, np.float16),
                        detected=np.asarray(det, bool), fps=np.float32(fps), src=job["rel"],
                        label=job["label"], group=job["group"])
    os.replace(tmp, job["out"])
    return "ok", len(det), int(sum(det)), time.time() - t0


def _quiet():
    """Pool initializer: MediaPipe / TFLite print many lines to stderr; keep the screen to our log lines.
    Errors inside a video are still caught in _work and reported as a [WARN ] line."""
    os.environ["GLOG_minloglevel"] = "2"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(fd, 2)


def _work(a):
    job, max_frames, max_side, cx = a
    try:
        return job, extract(job, max_frames, max_side, cx)
    except Exception as e:  # one bad video must not stop the run
        return job, ("error:" + type(e).__name__ + ":" + str(e)[:60], 0, 0, 0.0)


def probe(jobs, cpus, frames, max_side, cx, log):
    """Measure total frames/s for several worker counts on the same videos; return the best count."""
    cands = [n for n in (1, 2, 4, 6, 8, 12, 16, 24, 32) if n <= cpus]
    sample = jobs[: max(cands)]
    best, best_fps = 1, 0.0
    for n in cands:
        t0 = time.time()
        with mp_proc.Pool(n, initializer=_quiet) as pool:
            res = pool.map(_work, [(sample[i % len(sample)], frames, max_side, cx) for i in range(n)])
        dt = time.time() - t0
        tot = sum(r[1][1] for r in res)
        fps = tot / dt if dt > 0 else 0.0
        log("PROBE", f"workers {n:>2} : {tot:>5} frames in {dt:6.1f}s = {fps:7.1f} frames/s")
        if fps > best_fps * 1.05:
            best, best_fps = n, fps
    return best, best_fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", help="ROOT/<class>/<video>")
    ap.add_argument("--list", help="csv with path,label[,group]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=0, help="0 = choose by a probe")
    ap.add_argument("--probe_frames", type=int, default=300, help="frames per worker in the probe (short probes are dominated by model loading)")
    ap.add_argument("--max_side", type=int, default=0, help="shrink frames whose long side is larger (0 = keep)")
    ap.add_argument("--complexity", type=int, default=2, choices=[0, 1, 2], help="MediaPipe model size; course p1 = 2")
    ap.add_argument("--max_minutes", type=float, default=55.0, help="stop cleanly after this; run again to resume")
    ap.add_argument("--min_free_gb", type=float, default=20.0)
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos (tests)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log = Log(os.path.join(args.out, "g1_extract.log"))
    log("START", f"g1 extract keypoints -> {short(args.out)}")
    lock = RunLock(os.path.join(args.out, "g1.lock"))
    if not (args.videos or args.list) or (args.videos and args.list):
        log("STOP", "give exactly one of --videos or --list")
        return 2
    if not lock.acquire():
        log("STOP", f"another g1 run holds {short(lock.path)}; delete it only if no run is alive")
        return 2
    try:
        src = args.videos or args.list
        if not os.path.exists(src):
            log("STOP", f"input not found: {short(src)}")
            return 2
        fg = free_gb(args.out)
        log("GUARD", f"free disk at output {fg:.1f} GB (floor {args.min_free_gb:.0f} GB)")
        if fg < args.min_free_gb:
            log("STOP", f"free disk {fg:.1f} GB below floor {args.min_free_gb:.0f} GB")
            return 2
        jobs = list_jobs(args)
        if args.limit:
            jobs = jobs[: args.limit]
        todo = [j for j in jobs if not os.path.exists(j["out"])]
        classes = sorted({j["label"] for j in jobs})
        log("SETUP", f"videos {len(jobs)}  classes {len(classes)}  done before {len(jobs) - len(todo)}  todo {len(todo)}  complexity {args.complexity}")
        if not todo:
            log("DONE", f"nothing to do; {len(jobs)} videos already extracted")
            return 0
        cpus = os.cpu_count() or 1
        if args.workers:
            workers, fps_probe = args.workers, 0.0
            log("SETUP", f"workers {workers} (given)")
        else:
            log("STEP", f"probe worker count on {min(len(todo), 32)} videos, {args.probe_frames} frames each")
            workers, fps_probe = probe(todo, max(1, cpus - 1), args.probe_frames, args.max_side, args.complexity, log)
            log("SETUP", f"workers {workers} chosen ({fps_probe:.1f} frames/s measured, cpus {cpus})")

        log("STEP", f"extract {len(todo)} videos with {workers} workers, stop after {args.max_minutes:.0f} min")
        t0, n_ok, n_bad, frames, det = time.time(), 0, 0, 0, 0
        status = {}
        chunk = workers * 4
        with mp_proc.Pool(workers, initializer=_quiet) as pool:
            for c in range(0, len(todo), chunk):
                if (time.time() - t0) / 60 > args.max_minutes:
                    break
                for job, (st, nf, nd, _) in pool.imap_unordered(_work, [(j, 0, args.max_side, args.complexity) for j in todo[c:c + chunk]]):
                    status[job["path"]] = st
                    if st == "ok":
                        n_ok += 1
                        frames += nf
                        det += nd
                    else:
                        n_bad += 1
                        log("WARN", f"{st[:40]} : {short(job['path'], 90)}")
                el = time.time() - t0
                done = n_ok + n_bad
                rate = done / el if el > 0 else 0
                eta = (len(todo) - done) / rate if rate > 0 else 0
                log("PROG", f"{done:>6}/{len(todo)} videos  {frames / max(el, 1e-6):7.1f} fr/s  "
                    f"detected {det / max(frames, 1):.3f}  elapsed {fmt_time(el)}  eta {fmt_time(eta)}")
        save_json(os.path.join(args.out, f"g1_status_{time.strftime('%Y%m%d_%H%M%S')}.json"), status)
        left = len(todo) - n_ok - n_bad
        if left > 0:
            log("STOP", f"time limit: {n_ok} ok, {n_bad} failed, {left} left; run the same line again to resume")
            return 3
        log("DONE", f"{n_ok} ok, {n_bad} failed, {frames} frames, detected {det / max(frames, 1):.3f}, {fmt_time(time.time() - t0)}")
        return 0
    except Exception as e:
        log("FAIL", f"{type(e).__name__}: {e}")
        return 1
    finally:
        lock.release()
        log.close()


if __name__ == "__main__":
    sys.exit(main())
