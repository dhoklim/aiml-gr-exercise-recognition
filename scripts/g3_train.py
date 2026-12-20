"""g3: train the five models on dataset.npz (train split), choose the epoch on the val split.

baseline : course p3 setting (raw features, 30-frame windows stride 15, batch 16, 30 epochs, Adam 1e-3,
           best val window accuracy). Nothing else changed.
cnn1d    : same windows, --feat features.
free/fill: sets of 1..4 frames, judge: sets of 4 frames. Frames come from a 5 fps grid with a random phase,
           at least --gap_s apart when the video is long enough (the same rule GR uses at run time).

Output: OUT/seed<k>/<model>.pt (state_dict + config) and OUT/train_summary.json
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g_common import (Log, RunLock, features, feat_dim, fmt_time, gpu_status, load_dataset,  # noqa: E402
                      maybe_wandb, save_json, short, windows)
from g_models import SET_MODELS, WINDOW_MODELS, build  # noqa: E402

BASELINE = {"batch": 16, "epochs": 30, "lr": 1e-3}  # course p3_train_mlp.py


def grid_step(fps, cand_fps):
    return max(1, int(round(fps / cand_fps)))


def sample_set(T, n, step, min_c, rng):
    """n sorted frame indices from a grid of step frames with random phase, >= min_c grid cells apart."""
    phase = int(rng.integers(0, step)) if T > step else 0
    M = max(1, (T - 1 - phase) // step + 1)
    m = min_c if M - (n - 1) * (min_c - 1) >= n else 1
    if M - (n - 1) * (m - 1) < n:  # too short even without a gap: allow repeats
        return np.sort(rng.integers(0, T, size=n))
    s = np.sort(rng.choice(M - (n - 1) * (m - 1), size=n, replace=False)) + np.arange(n) * (m - 1)
    return phase + s * step


def make_sets(feats, labels, idx, per_video, fixed_n, step, min_c, rng):
    X, N, Y = [], [], []
    D = feats[idx[0]].shape[1]
    for i in idx:
        T = len(feats[i])
        for _ in range(per_video):
            n = fixed_n or int(rng.integers(1, 5))
            pos = sample_set(T, n, step, min_c, rng)
            x = np.zeros((4, D), np.float32)
            x[:n] = feats[i][pos]
            X.append(x)
            N.append(n)
            Y.append(labels[i])
    return (torch.tensor(np.stack(X)), torch.tensor(N, dtype=torch.long), torch.tensor(Y, dtype=torch.long))


def make_windows(feats, labels, idx):
    W, Y = [], []
    for i in idx:
        w = windows(feats[i])
        W.append(w)
        Y.extend([labels[i]] * len(w))
    W = [w for w in W if len(w)]
    return torch.tensor(np.concatenate(W)), torch.tensor(Y, dtype=torch.long)


def forward(model, kind, batch):
    return model(batch[0]) if kind in WINDOW_MODELS else model(batch[0], batch[1])


def accuracy(model, kind, data, device, bs=4096):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for s in range(0, len(data[-1]), bs):
            b = [t[s:s + bs].to(device) for t in data]
            correct += (forward(model, kind, b).argmax(1) == b[-1]).sum().item()
            total += len(b[-1])
    return correct / max(total, 1)


def probe_batch(kind, dim, C, data, device, log, cands=(64, 128, 256, 512, 1024, 2048)):
    """Measure training samples/s per batch size; return the smallest batch within 90% of the best,
    capped so that an epoch has at least 50 steps."""
    cap = max(cands[0], len(data[-1]) // 50)
    res = {}
    for b in cands:
        if b > cap:
            break
        model = build(kind, dim, C).to(device)
        opt = torch.optim.Adam(model.parameters(), 1e-3)
        steps = 30
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for s in range(steps):
            j = torch.randint(0, len(data[-1]), (b,))
            bt = [t[j].to(device) for t in data]
            loss = nn.functional.cross_entropy(forward(model, kind, bt), bt[-1])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        res[b] = steps * b / (time.time() - t0)
        log("PROBE", f"{kind:<6} batch {b:>5} : {res[b]:>10.0f} samples/s")
    best = max(res.values())
    return min(b for b, v in res.items() if v >= 0.9 * best), cap


def train_one(kind, tr, va, dim, C, cfg, device, log, wb, tag):
    model = build(kind, dim, C).to(device)
    opt = torch.optim.Adam(model.parameters(), cfg["lr"])
    lossf = nn.CrossEntropyLoss()
    best, best_state, hist = -1.0, None, []
    n = len(tr[-1])
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(n)
        tl, tc = 0.0, 0
        for s in range(0, n, cfg["batch"]):
            j = perm[s:s + cfg["batch"]]
            b = [t[j].to(device) for t in tr]
            out = forward(model, kind, b)
            loss = lossf(out, b[-1])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(j)
            tc += (out.argmax(1) == b[-1]).sum().item()
        va_acc = accuracy(model, kind, va, device)
        hist.append({"epoch": ep + 1, "train_loss": tl / n, "train_acc": tc / n, "val_acc": va_acc})
        if va_acc > best:
            best = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if wb:
            wb.log({f"{tag}/train_loss": tl / n, f"{tag}/val_acc": va_acc})
        el = time.time() - t0
        if (ep + 1) % max(1, cfg["epochs"] // 6) == 0 or ep + 1 == cfg["epochs"]:
            eta = el / (ep + 1) * (cfg["epochs"] - ep - 1)
            log("PROG", f"{tag:<16} ep {ep + 1:>3}/{cfg['epochs']} loss {tl / n:.3f} tr {tc / n:.3f} "
                f"val {va_acc:.3f} best {best:.3f} eta {fmt_time(eta)} | {gpu_status()}")
    return best_state, best, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset.npz from g2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=["baseline", "cnn1d", "free", "fill", "judge"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--feat", default="norm", choices=["raw", "norm", "norm_vel"], help="for my models; baseline is raw")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=0, help="my models; 0 = choose by a probe")
    ap.add_argument("--sets_per_video", type=int, default=16)
    ap.add_argument("--cand_fps", type=float, default=5.0)
    ap.add_argument("--gap_s", type=float, default=0.5)
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log = Log(os.path.join(args.out, "g3_train.log"))
    log("START", f"g3 train {' '.join(args.models)} seeds {args.seeds} -> {short(args.out, 60)}")
    lock = RunLock(os.path.join(args.out, "g3.lock"))
    if not lock.acquire():
        log("STOP", f"another g3 run holds {short(lock.path)}; delete it only if no run is alive")
        return 2
    try:
        if not os.path.exists(args.data):
            log("STOP", f"dataset not found: {short(args.data)}")
            return 2
        d = load_dataset(args.data)
        C, fps = len(d["classes"]), d["fps"]
        tr_idx = [i for i, s in enumerate(d["split"]) if s == "train"]
        va_idx = [i for i, s in enumerate(d["split"]) if s == "val"]
        if not tr_idx or not va_idx:
            log("STOP", f"need train and val videos (train {len(tr_idx)}, val {len(va_idx)})")
            return 2
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log("SETUP", f"classes {C}  train {len(tr_idx)}  val {len(va_idx)} videos  fps {fps}  device {device}")
        log("SETUP", f"feat {args.feat} (mine)  baseline raw  {gpu_status()}")
        step = max(1, int(round(fps / args.cand_fps)))
        min_c = max(1, int(np.ceil(args.gap_s * fps / step)))
        feats = {k: [features(p, k) for p in d["poses"]] for k in {"raw", args.feat}}
        wb = maybe_wandb(args.wandb, "aiml-final-gr", os.path.basename(os.path.abspath(args.out)), vars(args), log)
        summary = {"args": vars(args), "classes": d["classes"], "runs": {}}
        chosen = {}
        t_all = time.time()
        for seed in args.seeds:
            sd = os.path.join(args.out, f"seed{seed}")
            os.makedirs(sd, exist_ok=True)
            for kind in args.models:
                fk = "raw" if kind == "baseline" else args.feat
                dim = feat_dim(fk)
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                if kind in WINDOW_MODELS:
                    tr = make_windows(feats[fk], d["labels"], tr_idx)
                    va = make_windows(feats[fk], d["labels"], va_idx)
                else:
                    fixed = 4 if kind == "judge" else 0
                    tr = make_sets(feats[fk], d["labels"], tr_idx, args.sets_per_video, fixed, step, min_c, rng)
                    va = make_sets(feats[fk], d["labels"], va_idx, 4, fixed, step, min_c, np.random.default_rng(1000 + seed))
                if kind == "baseline":
                    cfg = dict(BASELINE)
                else:
                    cfg = {"batch": args.batch, "epochs": args.epochs, "lr": args.lr}
                    if not cfg["batch"]:
                        if kind not in chosen:
                            b, cap = probe_batch(kind, dim, C, tr, device, log)
                            chosen[kind] = b
                            log("SETUP", f"{kind}: batch {b} chosen by probe (cap {cap}); batch changes results")
                        cfg["batch"] = chosen[kind]
                torch.manual_seed(seed)  # the batch probe used the generator; start training from the seed
                tag = f"s{seed}/{kind}"
                log("STEP", f"{tag}: {len(tr[-1])} train / {len(va[-1])} val samples, batch {cfg['batch']}, "
                    f"{cfg['epochs']} epochs")
                state, best, hist = train_one(kind, tr, va, dim, C, cfg, device, log, wb, tag)
                torch.save({"state": state, "kind": kind, "feat": fk, "dim": dim, "classes": d["classes"],
                            "cfg": cfg, "fps": fps, "cand_fps": args.cand_fps, "gap_s": args.gap_s,
                            "val_acc": best}, os.path.join(sd, f"{kind}.pt"))
                summary["runs"][tag] = {"val_acc": best, "cfg": cfg, "history": hist}
                save_json(os.path.join(args.out, "train_summary.json"), summary)
        for kind in args.models:
            v = [summary["runs"][f"s{s}/{kind}"]["val_acc"] for s in args.seeds]
            log("PROG", f"{kind:<8} val acc mean {np.mean(v):.3f} sd {np.std(v):.3f} over {len(v)} seeds")
        if wb:
            wb.finish()
        log("DONE", f"{len(args.models)} models x {len(args.seeds)} seeds in {fmt_time(time.time() - t_all)}")
        return 0
    except Exception as e:
        log("FAIL", f"{type(e).__name__}: {e}")
        return 1
    finally:
        lock.release()
        log.close()


if __name__ == "__main__":
    sys.exit(main())
