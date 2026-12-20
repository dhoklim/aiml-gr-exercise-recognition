"""g2: keypoint files from g1 -> one dataset.npz (whole sequences per video, not windows).

Per video: drop if fewer than --min_detected frames had a person; fill the missing frames by linear
interpolation (--fill interp) or drop them (--fill drop, the course behaviour); resample to --fps.
Split: --split_csv (columns vid,split) if given; otherwise by group (participant) when groups exist,
else per class by video (like the course p2), with --val and --test fractions and --seed.

Output dataset.npz: poses (sumT,33,3), offsets (N+1), labels (N), split (N), group (N), vid (N), fps, meta_json.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g_common import Log, fill_missing, resample, save_json, short  # noqa: E402


def split_by_video(items, val, test, rng):
    """Per class, like the course p2: at least one train video; val/test only when the class has enough."""
    out = {}
    by_cls = defaultdict(list)
    for it in items:
        by_cls[it["label"]].append(it["vid"])
    for cls, vids in by_cls.items():
        vids = sorted(vids)
        rng.shuffle(vids)
        n = len(vids)
        n_test = min(max(1, round(n * test)), n - 2) if test > 0 and n >= 3 else 0
        n_val = min(max(1, round(n * val)), n - n_test - 1) if val > 0 and n - n_test >= 2 else 0
        for i, v in enumerate(vids):
            out[v] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
    return out


def split_by_group(items, val, test, rng):
    groups = sorted({it["group"] for it in items})
    rng.shuffle(groups)
    n = len(groups)
    n_test, n_val = max(1, round(n * test)) if test > 0 else 0, max(1, round(n * val)) if val > 0 else 0
    g_split = {g: ("test" if i < n_test else "val" if i < n_test + n_val else "train") for i, g in enumerate(groups)}
    return {it["vid"]: g_split[it["group"]] for it in items}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keypoints", required=True, help="output folder of g1")
    ap.add_argument("--out", required=True, help="folder for dataset.npz")
    ap.add_argument("--classes", help="text file, one class per line (order = label ids); default all folders")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--min_detected", type=int, default=30)
    ap.add_argument("--fill", choices=["interp", "drop"], default="interp")
    ap.add_argument("--split_csv")
    ap.add_argument("--all_split", choices=["train", "val", "test"],
                    help="put every video in this split (e.g. test for your own films, which never train)")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log = Log(os.path.join(args.out, "g2_build.log"))
    log("START", f"g2 build dataset {short(args.keypoints, 50)} -> {short(args.out, 50)}")
    try:
        if not os.path.isdir(args.keypoints):
            log("STOP", f"keypoint folder not found: {short(args.keypoints)}")
            return 2
        if args.classes:
            with open(args.classes, encoding="utf-8") as f:
                classes = [ln.strip() for ln in f if ln.strip()]
        else:
            classes = sorted(d for d in os.listdir(args.keypoints) if os.path.isdir(os.path.join(args.keypoints, d)))
        missing = [c for c in classes if not os.path.isdir(os.path.join(args.keypoints, c))]
        if missing:
            log("STOP", f"{len(missing)} classes have no keypoint folder, first: {missing[0]}")
            return 2
        log("SETUP", f"classes {len(classes)}  fps {args.fps}  fill {args.fill}  min_detected {args.min_detected}")

        items, dropped = [], Counter()
        for ci, cls in enumerate(classes):
            d = os.path.join(args.keypoints, cls)
            for fn in sorted(os.listdir(d)):
                if not fn.endswith(".npz") or fn.endswith(".tmp.npz"):
                    continue
                z = np.load(os.path.join(d, fn), allow_pickle=False)
                pose, det, fps = z["pose"], z["detected"].astype(bool), float(z["fps"])
                if det.sum() < args.min_detected:
                    dropped[cls] += 1
                    continue
                if fps <= 0:
                    log("WARN", f"fps unknown, assumed {args.fps}: {fn[:60]}")
                    fps = args.fps
                if args.fill == "interp":
                    pose = fill_missing(pose, det)
                else:
                    pose, det = pose[det], det[det]
                pose, _ = resample(pose, det, fps, args.fps)
                group = str(z["group"]) if "group" in z.files else ""
                vid = f"{cls}/{fn[:-4]}"
                items.append({"vid": vid, "label": ci, "group": group or vid, "pose": pose.astype(np.float32)})
        log("STEP", f"read {len(items)} videos, dropped {sum(dropped.values())} with < {args.min_detected} detected frames")
        for cls in classes:
            if dropped[cls]:
                log("WARN", f"dropped {dropped[cls]:>4} : {cls}")
        if not items:
            log("STOP", "no usable video")
            return 2

        rng = np.random.default_rng(args.seed)
        if args.all_split:
            split, mode = {it["vid"]: args.all_split for it in items}, f"all {args.all_split}"
        elif args.split_csv:
            with open(args.split_csv, newline="", encoding="utf-8") as f:
                given = {r["vid"]: r["split"] for r in csv.DictReader(f)}
            split = {it["vid"]: given.get(it["vid"], "") for it in items}
            n_none = sum(1 for v in split.values() if not v)
            if n_none:
                log("WARN", f"{n_none} videos not in split_csv are left out")
            mode = "csv"
        elif any(it["group"] != it["vid"] for it in items):
            split, mode = split_by_group(items, args.val, args.test, rng), "group"
        else:
            split, mode = split_by_video(items, args.val, args.test, rng), "video"
        items = [it for it in items if split[it["vid"]]]

        # leakage guard: a group must sit in one split only
        g2s = defaultdict(set)
        for it in items:
            g2s[it["group"]].add(split[it["vid"]])
        shared = [g for g, s in g2s.items() if len(s) > 1]
        if shared:
            log("STOP", f"{len(shared)} groups appear in more than one split, first: {shared[0][:60]}")
            return 2

        cnt = Counter((split[it["vid"]], it["label"]) for it in items)
        for s in ("train", "val", "test"):
            per = [cnt[(s, c)] for c in range(len(classes))]
            log("SETUP", f"{s:<5} videos {sum(per):>6}  per class min {min(per)} max {max(per)}  ({mode} split)")
        empty = [classes[c] for c in range(len(classes)) if cnt[("train", c)] == 0]
        if args.all_split and args.all_split != "train":
            empty = []  # a test-only dataset (own films) has no training video by design
            none = [classes[c] for c in range(len(classes)) if cnt[(args.all_split, c)] == 0]
            if none:
                log("WARN", f"{len(none)} classes have no video, first: {none[0]}")
        if empty:
            log("STOP", f"{len(empty)} classes have no training video, first: {empty[0]}")
            return 2

        lens = [len(it["pose"]) for it in items]
        offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        meta = {"classes": classes, "fps": args.fps, "fill": args.fill, "min_detected": args.min_detected,
                "split_mode": mode, "seed": args.seed, "dropped": dict(dropped)}
        path = os.path.join(args.out, "dataset.npz")
        tmp = path + ".tmp.npz"
        np.savez(tmp, poses=np.concatenate([it["pose"] for it in items]).astype(args.dtype), offsets=offsets,
                 labels=np.array([it["label"] for it in items], np.int64),
                 split=np.array([split[it["vid"]] for it in items]), group=np.array([it["group"] for it in items]),
                 vid=np.array([it["vid"] for it in items]), fps=np.float32(args.fps), meta_json=json.dumps(meta))
        os.replace(tmp, path)
        save_json(os.path.join(args.out, "labels.json"), {c: i for i, c in enumerate(classes)})
        log("DONE", f"{len(items)} videos, {offsets[-1]} frames, mean {np.mean(lens) / args.fps:.1f}s -> {short(path, 60)}")
        return 0
    except Exception as e:
        log("FAIL", f"{type(e).__name__}: {e}")
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
