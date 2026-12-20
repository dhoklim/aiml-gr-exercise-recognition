"""g2s: long videos (several exercises one after another) -> sessions.npz for scene b of g4 / g5.

Input : --keypoints  g1 output for the long videos (any folder layout; every *.npz below it is read)
        --segments   CSV with columns video,start_s,end_s,class  (video = file name, with or without extension;
                     one row per exercise segment, times in seconds of the original video)
        --classes    text file, one class per line, the SAME file and order as the training dataset
Per video the pose is processed exactly like g2: drop if fewer than --min_detected frames had a person,
fill missing frames by linear interpolation, resample to --fps. Segment times become frame indices at --fps;
--trim_s cuts that many seconds from both ends of each segment (exercise changes are not instantaneous).
Frames outside every segment stay in the session (they are part of the video) but carry no label.

Output sessions.npz: poses (sumT,33,3), offsets (N+1), vid (N), fps, segs_json (per session [[start, end, class id]]),
meta_json (classes, trim_s, ...).
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g_common import Log, fill_missing, resample, short  # noqa: E402


def video_key(name):
    return os.path.splitext(os.path.basename(str(name).strip()))[0].lower()


def read_segments(path, classes, log):
    """Returns {video key: [(start_s, end_s, class id)]} or None after a STOP line."""
    cid = {c: i for i, c in enumerate(classes)}
    out = defaultdict(list)
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    need = {"video", "start_s", "end_s", "class"}
    if not rows or not need <= set(rows[0].keys()):
        log("STOP", f"segments CSV needs columns {sorted(need)}: {short(path)}")
        return None
    for n, r in enumerate(rows, start=2):
        cls = r["class"].strip()
        if cls not in cid:
            log("STOP", f"segments line {n}: class '{cls[:40]}' is not in --classes")
            return None
        try:
            a, b = float(r["start_s"]), float(r["end_s"])
        except ValueError:
            log("STOP", f"segments line {n}: start_s / end_s are not numbers")
            return None
        if not 0 <= a < b:
            log("STOP", f"segments line {n}: needs 0 <= start_s < end_s, got {a} {b}")
            return None
        out[video_key(r["video"])].append((a, b, cid[cls]))
    for k, segs in out.items():
        segs.sort()
        for (a0, b0, _), (a1, _, _) in zip(segs, segs[1:]):
            if a1 < b0:
                log("STOP", f"segments of video '{k[:40]}' overlap ({a0}-{b0} and {a1}-...)")
                return None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keypoints", required=True, help="g1 output folder of the long videos")
    ap.add_argument("--segments", required=True, help="CSV video,start_s,end_s,class")
    ap.add_argument("--classes", required=True, help="class list of the training dataset (same order)")
    ap.add_argument("--out", required=True, help="folder for sessions.npz")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--min_detected", type=int, default=30)
    ap.add_argument("--trim_s", type=float, default=0.0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log = Log(os.path.join(args.out, "g2s_build.log"))
    log("START", f"g2s build sessions {short(args.keypoints, 50)} -> {short(args.out, 50)}")
    try:
        for p, what in ((args.keypoints, "keypoint folder"), (args.segments, "segments CSV"), (args.classes, "class list")):
            if not os.path.exists(p):
                log("STOP", f"{what} not found: {short(p)}")
                return 2
        with open(args.classes, encoding="utf-8") as f:
            classes = [ln.strip() for ln in f if ln.strip()]
        segs_s = read_segments(args.segments, classes, log)
        if segs_s is None:
            return 2
        files = {}
        for dirpath, _, fns in os.walk(args.keypoints):
            for fn in sorted(fns):
                if fn.endswith(".npz") and not fn.endswith(".tmp.npz"):
                    z = np.load(os.path.join(dirpath, fn), allow_pickle=False)
                    key = video_key(str(z["src"])) if "src" in z.files else video_key(fn)
                    if key in files:
                        log("STOP", f"two keypoint files for video '{key[:40]}'")
                        return 2
                    files[key] = os.path.join(dirpath, fn)
        missing = [k for k in segs_s if k not in files]
        if missing:
            log("STOP", f"{len(missing)} videos in the CSV have no keypoint file, first: {missing[0][:50]}")
            return 2
        unlabelled = [k for k in files if k not in segs_s]
        if unlabelled:
            log("WARN", f"{len(unlabelled)} keypoint files have no segment and are left out, first: {unlabelled[0][:50]}")
        log("SETUP", f"classes {len(classes)}  videos {len(segs_s)}  segments {sum(map(len, segs_s.values()))}  "
            f"fps {args.fps}  trim {args.trim_s}s")

        poses, vids, all_segs, cover = [], [], [], Counter()
        for key in sorted(segs_s):
            z = np.load(files[key], allow_pickle=False)
            pose, det, fps = z["pose"], z["detected"].astype(bool), float(z["fps"])
            if det.sum() < args.min_detected:
                log("WARN", f"skip {key[:40]}: only {int(det.sum())} frames with a person")
                continue
            if fps <= 0:
                log("WARN", f"fps unknown, assumed {args.fps}: {key[:40]}")
                fps = args.fps
            n_in = len(pose)
            pose = fill_missing(pose, det)
            pose, _ = resample(pose, det, fps, args.fps)
            T = len(pose)
            segs = []
            for a, b, c in segs_s[key]:
                if a * fps >= n_in:
                    log("WARN", f"{key[:40]}: segment {a}-{b}s starts after the video ends ({n_in / fps:.1f}s), left out")
                    continue
                s0 = int(round((a + args.trim_s) * args.fps))
                s1 = min(T, int(round((b - args.trim_s) * args.fps)))
                if s1 - s0 < 1:
                    log("WARN", f"{key[:40]}: segment {a}-{b}s is empty after trimming, left out")
                    continue
                segs.append([s0, s1, c])
                cover[c] += 1
            if not segs:
                log("WARN", f"skip {key[:40]}: no usable segment")
                continue
            present = {s[2] for s in segs}
            if len(classes) - len(present) < 3:
                log("WARN", f"{key[:40]}: {len(present)} classes present, fewer than 3 absent ones; g4 will skip "
                    "items that cannot get 3 absent options")
            poses.append(pose.astype(np.float32))
            vids.append(key)
            all_segs.append(segs)
            log("STEP", f"{key[:40]:<40} {T / args.fps:6.1f}s  segments {len(segs)}  classes "
                f"{','.join(classes[c][:12] for c in sorted(present))[:70]}")
        if not poses:
            log("STOP", "no usable session")
            return 2
        for c, name in enumerate(classes):
            if not cover[c]:
                log("WARN", f"class with no segment: {name}")
        lens = [len(p) for p in poses]
        offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        meta = {"classes": classes, "fps": args.fps, "trim_s": args.trim_s, "min_detected": args.min_detected,
                "segments_csv": os.path.basename(args.segments)}
        path = os.path.join(args.out, "sessions.npz")
        tmp = path + ".tmp.npz"
        np.savez(tmp, poses=np.concatenate(poses), offsets=offsets, vid=np.array(vids), fps=np.float32(args.fps),
                 segs_json=json.dumps(all_segs), meta_json=json.dumps(meta))
        os.replace(tmp, path)
        log("DONE", f"{len(poses)} sessions, {sum(len(s) for s in all_segs)} segments, "
            f"{offsets[-1] / args.fps / 60:.1f} min -> {short(path, 60)}")
        return 0
    except Exception as e:
        log("FAIL", f"{type(e).__name__}: {e}")
        return 1
    finally:
        log.close()


def load_sessions(path):
    """sessions.npz -> (classes, [{pose, segs:[(start,end,label)], group, vid}])."""
    z = np.load(path, allow_pickle=False)
    off, allp = z["offsets"], z["poses"]
    segs = json.loads(str(z["segs_json"]))
    meta = json.loads(str(z["meta_json"]))
    out = []
    for i, v in enumerate(z["vid"]):
        out.append({"pose": allp[off[i]:off[i + 1]].astype(np.float32), "segs": [tuple(s) for s in segs[i]],
                    "group": str(v), "vid": str(v)})
    return meta["classes"], out


if __name__ == "__main__":
    sys.exit(main())
