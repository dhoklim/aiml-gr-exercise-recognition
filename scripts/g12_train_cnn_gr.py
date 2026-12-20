"""g12: train the final GR models: search (win_free.pt) and judge (win_judge.pt), a 1D CNN reading 1-second windows.

Same models and settings as g10 (16 window sets per clip, batch 128 or 64, 30 epochs, Adam 1e-3, best val epoch), training
only, from one dataset.npz. g4 and g6 use the result with --win_models.
run : g12 --data ds/dataset.npz --out OUT          writes OUT/seed<k>/win_free.pt and win_judge.pt
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g3_train  # noqa: E402
import g8_window_gr as g8  # noqa: E402
from g10_cnn_gr import cbuild  # noqa: E402
from g_common import Log, RunLock, features, fmt_time, gpu_status, load_dataset, short  # noqa: E402

KINDS = (("free", 0), ("judge", 4))  # windows per training set, 0 = 1..4


def load_win(folder, seed, classes, device):
    """The two models of one seed. Stops on another class list, because the answers would be wrong without notice."""
    M = {}
    for kind, _ in KINDS:
        p = os.path.join(folder, f"seed{seed}", f"win_{kind}.pt")
        if not os.path.exists(p):
            raise FileNotFoundError(f"model missing: {short(p)}")
        ck = torch.load(p, map_location="cpu", weights_only=True)
        if list(ck["classes"]) != list(classes):
            raise ValueError(f"{short(p, 50)} has other classes")
        m = cbuild(kind, ck["dim"], len(ck["classes"]))
        m.load_state_dict(ck["state"])
        M[kind] = m.to(device).eval()
    return M


def gr_windows(M, pose, opts, device):
    """The final GR on one pose sequence (T,33,3) at 30 fps. Returns the answer (index into opts), its probability among
    opts, the chosen windows (index, start frame = index * 15), and the answer for 4 even windows with the same judge."""
    from g4_gr_eval import judge_pred, set_logits, stepwise, uniform_idx
    w = g8.win(features(pose, "norm"))
    FW, ct = torch.tensor(w.reshape(len(w), -1), device=device), torch.arange(len(w), device=device) * g8.STRIDE
    with torch.no_grad():
        sets, sc = stepwise(M["free"], FW, ct, opts, g8.LEN, mode="all")
        pick = sets[int(sc.argmax())].tolist()
        a = judge_pred(M["judge"], FW, pick, opts)
        p = torch.softmax(set_logits(M["judge"], FW[torch.tensor(pick, device=device)][None], torch.tensor([4], device=device)), -1)[0, opts]
        even = uniform_idx(0, len(w))
        return a, float(p[a] / p.sum()), pick, judge_pred(M["judge"], FW, even, opts), even


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=0, help="0 = 128, or 64 when 128 leaves fewer than 50 steps per epoch (the g3/g10 rule)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log = Log(os.path.join(args.out, "g12_train.log"))
    log("START", f"g12 train the CNN GR models, seeds {args.seeds} -> {short(args.out, 60)}")
    lock = RunLock(os.path.join(args.out, "g12.lock"))
    if not lock.acquire():
        log("STOP", f"another g12 run holds {short(lock.path)}")
        return 2
    try:
        t0 = time.time()
        if not os.path.exists(args.data):
            log("STOP", f"dataset not found: {short(args.data)}")
            return 2
        d, dev = load_dataset(args.data), torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if abs(d["fps"] - 30) > 1e-6:
            log("STOP", f"the windows are 1 s at 30 fps, this dataset has {d['fps']} fps")
            return 2
        W = [g8.win(features(p, "norm")) for p in d["poses"]]
        W = [w.reshape(len(w), -1) for w in W]
        idx = {s: [i for i, v in enumerate(d["split"]) if v == s] for s in ("train", "val")}
        if not idx["train"] or not idx["val"]:
            log("STOP", "the dataset has no train or no val split")
            return 2
        C, dim = len(d["classes"]), W[0].shape[1]
        batch = args.batch or (128 if 16 * len(idx["train"]) // 50 >= 128 else 64)
        log("SETUP", f"classes {C}  train {len(idx['train'])}  val {len(idx['val'])} clips  batch {batch}  epochs {args.epochs}  Adam 1e-3  {dev}  {gpu_status()}")
        g3_train.build = cbuild
        for s in args.seeds:
            os.makedirs(os.path.join(args.out, f"seed{s}"), exist_ok=True)
            for kind, n in KINDS:
                tr = g3_train.make_sets(W, d["labels"], idx["train"], 16, n, 1, g8.MIN_C, np.random.default_rng(s))
                va = g3_train.make_sets(W, d["labels"], idx["val"], 4, n, 1, g8.MIN_C, np.random.default_rng(1000 + s))
                cfg = {"batch": batch, "epochs": args.epochs, "lr": 1e-3}
                torch.manual_seed(s)
                state, best, _ = g3_train.train_one(kind, tr, va, dim, C, cfg, dev, log, None, f"s{s}/win_{kind}")
                torch.save({"state": state, "kind": kind, "dim": dim, "classes": d["classes"], "cfg": cfg, "val_acc": best, "unit": "window",
                            "fps": d["fps"]}, os.path.join(args.out, f"seed{s}", f"win_{kind}.pt"))
        log("DONE", f"{len(args.seeds)} seeds x 2 models in {fmt_time(time.time() - t0)}")
        return 0
    except Exception as e:
        log("FAIL", f"{type(e).__name__}: {e}")
        return 1
    finally:
        lock.release()
        log.close()


if __name__ == "__main__":
    sys.exit(main())
