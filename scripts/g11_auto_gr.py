"""g11: CNN window GR that decides how many windows to keep (g10 with one change: the number of windows).

rule   : per option add the best next window while the search score (log p of the option, all-class softmax) rises;
         stop at the first step that does not raise it. 1..4 windows. No threshold to tune. Then the options compete.
judge  : judgev = the g10 judge trained on 1..4 windows (fewer than 4: the slots repeat them in time order).
lines  : gr_ca (auto), gr_c4 (always 4), gr_c1 (one window, no judge), gr_ca_search (auto, no judge).

run    : g11 --data ds/dataset.npz --g10 <g10 out> --models <g3 out> --split K --idle idle.npz --out OUT     (Kaggle)
merge  : g11 --merge OUT0 OUT1 ... --out OUT
The functions here are also used by u3_cnn_gr.py (UCF101).
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g10_cnn_gr as g10  # noqa: E402
import g3_train  # noqa: E402
import g8_window_gr as g8  # noqa: E402
from g_common import Log, RunLock, features, fmt_time, gpu_status, load_dataset, save_json, short  # noqa: E402
from g4_gr_eval import build_items, judge_pred, set_logits  # noqa: E402

LEN, STRIDE, KMAX = g8.LEN, g8.STRIDE, 4
PAIRS = [("gr_ca", "gr_c4"), ("gr_ca", "cnn_max"), ("gr_ca", "gr_f4"), ("gr_ca", "cnn_mean"), ("gr_ca", "base_mean"),
         ("gr_ca", "base_max"), ("gr_ca", "gr_c1"), ("gr_ca", "gr_ca_search"), ("gr_c1", "cnn_max")]


def build(kind, dim, C, window=30):
    return g10.cbuild("judge" if kind == "judgev" else kind, dim, C)


def search_path(free, FW, ct, opts, gap=LEN):
    """The greedy search of g4 stepwise, keeping every step. Each window is encoded once (same numbers in eval mode).
    Returns [sets after k windows (O,k)] and the scores (KMAX,O)."""
    H = free.enc(FW)
    O, Nc, dev = len(opts), len(FW), FW.device
    sel, ar, col = torch.zeros(O, 0, dtype=torch.long, device=dev), torch.arange(Nc, device=dev), torch.tensor(opts, device=dev)
    sets, scores = [], []
    for k in range(KMAX):
        base = H[sel].sum(1) if k else H.new_zeros(O, H.shape[1])
        lp = torch.log_softmax(free.head((base[:, None] + H[None]) / (k + 1)), -1)  # (O,Nc,C)
        s = lp[torch.arange(O, device=dev), :, col]
        if k:
            taken = (ar[None, :, None] == sel[:, None]).any(2)
            bad = taken | ((ct[None, :, None] - ct[sel][:, None]).abs() < gap).any(2)
            bad = torch.where(bad.all(1, keepdim=True), taken, bad)
            bad = torch.where(bad.all(1, keepdim=True), torch.zeros_like(bad), bad)
            s = s.masked_fill(bad, float("-inf"))
        best = s.argmax(1)
        scores.append(s[torch.arange(O, device=dev), best])
        sel = torch.sort(torch.cat([sel, best[:, None]], 1), 1).values
        sets.append(sel)
    return sets, torch.stack(scores)


def stop_k(scores):
    """Per option the number of windows: the last step before the first one that does not raise the score."""
    up = (scores[1:] > scores[:-1]).long().cumprod(0)
    return 1 + up.sum(0)


def answers(M, FW, ct, opts):
    """Predictions (index into opts) and the chosen windows of every line."""
    sets, sc = search_path(M["free"], FW, ct, opts)
    k = stop_k(sc)
    sa = sc[k - 1, torch.arange(len(opts), device=sc.device)]
    w = int(sa.argmax())
    auto, four, one = sets[int(k[w]) - 1][w].tolist(), sets[3][int(sc[3].argmax())].tolist(), int(sc[0].argmax())
    X, n = FW[torch.tensor(auto, device=FW.device)][None], torch.tensor([len(auto)], device=FW.device)
    return ({"gr_ca": int(set_logits(M["judgev"], X, n)[0, opts].argmax()), "gr_ca_search": w,
             "gr_c4": judge_pred(M["judge"], FW, four, opts), "gr_c1": one}, {"gr_ca": auto, "gr_c4": four, "gr_c1": sets[0][one].tolist()})


def main():
    ap = argparse.ArgumentParser()
    for n in ("--data", "--g10", "--models", "--idle"):
        ap.add_argument(n)
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--merge", nargs="+")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log = Log(os.path.join(args.out, "g11_auto_gr.log"))
    log("START", f"g11 {'merge ' + str(len(args.merge)) + ' splits' if args.merge else 'auto CNN GR, split ' + str(args.split)} -> {short(args.out, 60)}")
    lock = RunLock(os.path.join(args.out, "g11.lock"))
    if not lock.acquire():
        log("STOP", f"another g11 run holds {short(lock.path)}")
        return 2
    g8.MAIN = PAIRS
    names = {"a": "short clips", "b": "joined long videos", "c": "one exercise + idle runs"}
    try:
        t0 = time.time()
        need = [os.path.join(m, "results.json") for m in args.merge] if args.merge else \
            [args.data, args.idle, os.path.join(args.g10 or "", "results.json")] + \
            [os.path.join(args.g10 or "", f"seed{s}", f"win_{k}.pt") for s in args.seeds for k in ("free", "judge")]
        miss = [p for p in need if not p or not os.path.exists(p)]
        if miss:
            log("STOP", f"file missing: {short(miss[0])}")
            return 2
        res = {"args": vars(args), "scenes": {}}
        if args.merge:
            R = [json.load(open(f, encoding="utf-8")) for f in need]
            for sc in "abc":
                rows = [x for r in R for x in r["scenes"][sc]["rows"]]
                res["scenes"][sc] = g8.summarise(rows, log, f"all splits, {names[sc]}")
                log("PROG", "windows kept by gr_ca: " + "  ".join(f"{k}: {np.mean([x['k' + str(k)] for x in rows]):.2f}" for k in range(1, 5)))
            save_json(os.path.join(args.out, "results.json"), res)
            log("DONE", f"merged {len(R)} splits")
            return 0
        d = load_dataset(args.data)
        dev, C = torch.device("cuda" if torch.cuda.is_available() else "cpu"), len(d["classes"])
        W = [g8.win(features(p, "norm")) for p in d["poses"]]
        W = [w.reshape(len(w), -1) for w in W]
        log("SETUP", f"classes {C}  videos {len(W)}  {dev}  {gpu_status()} | batch 128, epochs 30, Adam 1e-3, as in g10")
        idx = {s: [i for i, v in enumerate(d["split"]) if v == s] for s in ("train", "val")}
        g3_train.build = build
        M = {}
        for s in args.seeds:
            M[s] = {}
            for kind in ("free", "judge"):
                m = build(kind, W[0].shape[1], C)
                m.load_state_dict(torch.load(os.path.join(args.g10, f"seed{s}", f"win_{kind}.pt"), map_location="cpu", weights_only=True)["state"])
                M[s][kind] = m.to(dev).eval()
            tr = g3_train.make_sets(W, d["labels"], idx["train"], 16, 0, 1, g8.MIN_C, np.random.default_rng(s))
            va = g3_train.make_sets(W, d["labels"], idx["val"], 4, 0, 1, g8.MIN_C, np.random.default_rng(1000 + s))
            torch.manual_seed(s)
            state, best, _ = g3_train.train_one("judgev", tr, va, W[0].shape[1], C, {"batch": 128, "epochs": 30, "lr": 1e-3}, dev, log, None, f"s{s}/judgev")
            m = build("judgev", W[0].shape[1], C)
            m.load_state_dict(state)
            M[s]["judgev"] = m.to(dev).eval()
        idle, ivid = g10.g9.load_idle(args.idle)
        old = json.load(open(need[2], encoding="utf-8"))["scenes"]
        todo = {sc: build_items(d, sc, np.random.default_rng(0), 5) for sc in "ab"}
        todo["c"] = g10.g9.make_items(d, idle, ivid, 4, 0, np.random.default_rng(100 + args.split))
        for sc, (S, items) in todo.items():
            rows = [defaultdict(list) for _ in items]
            for s in args.seeds:
                for it, (sid, ans, opts, seg) in enumerate(items):
                    w = g8.win(features(S[sid]["pose"], "norm"))
                    FW = torch.tensor(w.reshape(len(w), -1), device=dev)
                    with torch.no_grad():
                        pr, pk = answers(M[s], FW, torch.arange(len(w), device=dev) * STRIDE, opts)
                    s0, s1, _ = S[sid]["segs"][seg]
                    for ln, p in pr.items():
                        rows[it][ln].append(int(opts[p] == ans))
                    for k in range(1, 5):
                        rows[it][f"k{k}"].append(int(len(pk["gr_ca"]) == k))
                    rows[it]["share_gr_ca"].append(np.mean([s0 <= i * STRIDE + LEN // 2 < s1 for i in pk["gr_ca"]]))
            rows = [{k: float(np.mean(v)) for k, v in r.items()} for r in rows]
            o = old[sc]["rows"]
            if len(o) != len(rows) or any(x["ans"] != it[1] for x, it in zip(o, items)):
                raise ValueError(f"scene {sc}: the stored items are others")
            off = sum(abs(x["gr_c4"] - r["gr_c4"]) > 1e-9 for x, r in zip(o, rows))
            if off:
                raise ValueError(f"scene {sc}: {off} stored gr_c4 answers are not reproduced")
            rows = [{**x, **r} for x, r in zip(o, rows)]
            res["scenes"][sc] = {**g8.summarise(rows, log, names[sc]), "rows": rows}
        save_json(os.path.join(args.out, "results.json"), res)
        log("DONE", f"auto GR {len(args.seeds)} seeds in {fmt_time(time.time() - t0)}")
        return 0
    except Exception as e:
        log("FAIL", f"{type(e).__name__}: {e}")
        return 1
    finally:
        lock.release()
        log.close()


if __name__ == "__main__":
    sys.exit(main())
