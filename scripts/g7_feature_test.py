"""g7: one change at a time - which pose features should the course baseline MLP read?

Model, window (30 frames, stride 15), batch 16, 30 epochs, Adam 1e-3 and the epoch choice stay as in the course p3.
Only the input changes: raw (course), norm (hip centre, torso length, facing), norm_vel (norm + frame difference).
Score: one answer per test video = mean of the window probabilities. Difference to raw = same videos, seed mean,
+- standard error over videos. Output: OUT/results.json, OUT/confusion_<feat>.csv (rows = true class).
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g_common import Log, RunLock, feat_dim, features, fmt_time, gpu_status, load_dataset, save_json, short, windows  # noqa: E402
from g_models import build  # noqa: E402
from g3_train import BASELINE, make_windows, train_one  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--feats", nargs="+", default=["raw", "norm", "norm_vel"], choices=["raw", "norm", "norm_vel"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log = Log(os.path.join(args.out, "g7_feature_test.log"))
    log("START", f"g7 feature test {' '.join(args.feats)} seeds {args.seeds} -> {short(args.out, 60)}")
    lock = RunLock(os.path.join(args.out, "g7.lock"))
    if not lock.acquire():
        log("STOP", f"another g7 run holds {short(lock.path)}")
        return 2
    try:
        if not os.path.exists(args.data):
            log("STOP", f"dataset not found: {short(args.data)}")
            return 2
        if args.feats[0] != "raw":
            log("STOP", "the first feature must be raw (the comparison line)")
            return 2
        d = load_dataset(args.data)
        C, y = len(d["classes"]), d["labels"]
        idx = {s: [i for i, v in enumerate(d["split"]) if v == s] for s in ("train", "val", "test")}
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        te = [i for i in idx["test"] if len(d["poses"][i]) >= 30]
        log("SETUP", f"classes {C}  train {len(idx['train'])}  val {len(idx['val'])}  test {len(te)} videos  {gpu_status()}")
        if len(te) < len(idx["test"]):
            log("WARN", f"{len(idx['test']) - len(te)} test videos shorter than 30 frames are left out")
        t0, ok, pred, val = time.time(), {}, {}, {}
        for k in args.feats:
            F = [features(p, k) for p in d["poses"]]
            tr, va = make_windows(F, y, idx["train"]), make_windows(F, y, idx["val"])
            ok[k], pred[k], val[k] = [], [], []
            for seed in args.seeds:
                torch.manual_seed(seed)
                state, best, _ = train_one("baseline", tr, va, feat_dim(k), C, dict(BASELINE), device, log, None, f"s{seed}/{k}")
                m = build("baseline", feat_dim(k), C).to(device)
                m.load_state_dict(state)
                m.eval()
                with torch.no_grad():
                    pr = [int(m(torch.tensor(windows(F[i])).to(device)).softmax(1).mean(0).argmax()) for i in te]
                pred[k].append(pr)
                ok[k].append([int(a == y[i]) for a, i in zip(pr, te)])
                val[k].append(best)
        res = {"args": vars(args), "classes": d["classes"], "test_vid": [d["vid"][i] for i in te], "feats": {}}
        base = np.mean(ok["raw"], 0)
        for k in args.feats:
            a = np.array(ok[k], float)
            diff = a.mean(0) - base
            se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
            res["feats"][k] = {"test_acc": float(a.mean()), "test_sd_seeds": float(a.mean(1).std()), "val_window_acc": val[k],
                               "minus_raw": float(diff.mean()), "se": se, "correct": ok[k], "pred": pred[k]}
            log("PROG", f"{k:<9} test video acc {a.mean():.3f} sd {a.mean(1).std():.3f}   minus raw {diff.mean():+.3f} +- {se:.3f}")
            cm = np.zeros((C, C), int)
            for pr in pred[k]:
                for p, i in zip(pr, te):
                    cm[y[i], p] += 1
            with open(os.path.join(args.out, f"confusion_{k}.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["true \\ predicted"] + d["classes"])
                for c in range(C):
                    w.writerow([d["classes"][c]] + cm[c].tolist())
        save_json(os.path.join(args.out, "results.json"), res)
        log("DONE", f"{len(args.feats)} features x {len(args.seeds)} seeds in {fmt_time(time.time() - t0)}")
        return 0
    except Exception as e:
        log("FAIL", f"{type(e).__name__}: {e}")
        return 1
    finally:
        lock.release()
        log.close()


if __name__ == "__main__":
    sys.exit(main())
