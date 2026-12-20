"""g10: GR over 1-second windows with a 1D CNN reading each window (g8 with one change: the window reader).

search : every window -> CNN (the cnn1d body) -> mean of the 1..4 chosen windows -> classifier.
judge  : 4 windows in time order, each -> CNN -> 4 features side by side -> classifier.
Selection, windows, features (norm), all-class softmax, training sets, epochs: as in g8.
scenes : a short clips, b joined long videos (g8 items), c one exercise + idle runs (g9 items).
lines  : gr_c4, uni_c4 (4 even windows, same judge), gr_c4_search (no judge: the winner of the search),
         cnn_mean, cnn_max, cnn_top4 (no GR: per option the 4 best cnn1d windows, averaged).
         Older lines (base_*, gr_f4, gr_w4) are joined from the stored g8/g9 rows after checking the items.

run   : g10 --data ds/dataset.npz --models <g3 out> --old_g8 <g8 out> --old_g9 <g9 out> --split K --idle idle.npz --out OUT
merge : g10 --merge OUT0 OUT1 ... --out OUT
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g3_train  # noqa: E402
import g8_window_gr as g8  # noqa: E402
import g9_one_exercise as g9  # noqa: E402
from g_common import Log, RunLock, features, fmt_time, gpu_status, load_dataset, save_json, short  # noqa: E402
from g_models import fill_slots  # noqa: E402
from g4_gr_eval import build_items, judge_pred, load_models, stepwise, uniform_idx  # noqa: E402

LEN, STRIDE = g8.LEN, g8.STRIDE
OLD = ("base_mean", "base_max", "uni_f4", "gr_f4", "uni_w4", "gr_w4")
PAIRS = [("gr_c4", "gr_f4"), ("gr_c4", "gr_w4"), ("gr_c4", "cnn_max"), ("gr_c4", "cnn_mean"), ("gr_c4", "base_mean"),
         ("gr_c4", "base_max"), ("gr_c4", "uni_c4"), ("gr_c4", "cnn_top4"), ("gr_c4", "gr_c4_search"),
         ("gr_c4_search", "cnn_max"), ("cnn_top4", "cnn_max")]


class WinCNN(nn.Module):
    """(N, LEN*D) -> (N, width): the body of cnn1d."""

    def __init__(self, dim, width=128):
        super().__init__()
        self.d = dim // LEN
        self.net = nn.Sequential(
            nn.Conv1d(self.d, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(),
            nn.Conv1d(width, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten())

    def forward(self, x):
        return self.net(x.reshape(len(x), LEN, self.d).transpose(1, 2))


class CnnFree(nn.Module):
    def __init__(self, dim, C, width=128, hidden=256):
        super().__init__()
        self.enc = WinCNN(dim, width)
        self.head = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, C))

    def forward(self, x, n):  # only the first n[b] windows are read: padding must not enter the BatchNorm
        mask = torch.arange(x.shape[1], device=x.device)[None] < n[:, None]
        e = self.enc(x[mask])
        h = e.new_zeros(x.shape[0], x.shape[1], e.shape[1])
        h[mask] = e
        return self.head(h.sum(1) / n[:, None].float())


class CnnJudge(nn.Module):
    def __init__(self, dim, C, width=128, hidden=256):
        super().__init__()
        self.enc = WinCNN(dim, width)
        self.head = nn.Sequential(nn.Linear(4 * width, hidden), nn.ReLU(), nn.Linear(hidden, C))

    def forward(self, x, n):
        x = fill_slots(x, n)
        return self.head(self.enc(x.flatten(0, 1)).reshape(len(x), -1))


def cbuild(kind, dim, C, window=30):
    return {"free": CnnFree, "judge": CnnJudge}[kind](dim, C)


def evaluate(d, sessions, items, models_dir, wm, seeds, device):
    rows = [defaultdict(list) for _ in items]
    for seed in seeds:
        cnn, ck = load_models(models_dir, seed, device)["cnn1d"]
        sid_c = None
        for it, (sid, ans, opts, seg) in enumerate(items):
            S = sessions[sid]
            if sid != sid_c:
                sid_c = sid
                with torch.no_grad():
                    P = torch.softmax(cnn(torch.tensor(g8.win(features(S["pose"], ck["feat"])), device=device)), -1).cpu().numpy()
                w = g8.win(features(S["pose"], "norm"))
                FW = torch.tensor(w.reshape(len(w), -1), device=device)
                ct = torch.arange(len(w), device=device) * STRIDE
            a, (s0, s1, _) = opts.index(ans), S["segs"][seg]
            with torch.no_grad():
                sets, sc = stepwise(wm[seed]["free"], FW, ct, opts, LEN, mode="all")
                g, u = sets[int(sc.argmax())].tolist(), uniform_idx(0, len(FW))
                pr = {"cnn_mean": int(P[:, opts].mean(0).argmax()), "cnn_max": int(P[:, opts].max(0).argmax()),
                      "cnn_top4": g8.top4(P, opts), "gr_c4_search": int(sc.argmax()),
                      "uni_c4": judge_pred(wm[seed]["judge"], FW, u, opts), "gr_c4": judge_pred(wm[seed]["judge"], FW, g, opts)}
            for ln, p in pr.items():
                rows[it][ln].append(int(p == a))
            for ln, v in (("in_gr_c4", g), ("in_uni_c4", u)):
                rows[it][ln].append(sum(s0 <= i * STRIDE + LEN // 2 < s1 for i in v))
    return [{"vid": sessions[sid]["vid"].split("+")[seg], "ans": ans, **{k: float(np.mean(v)) for k, v in r.items()}}
            for (sid, ans, opts, seg), r in zip(items, rows)]


def join(new, old, what):
    """Add the stored lines. The items must be the same ones, shown by clip, answer and both cnn1d lines."""
    if len(new) != len(old):
        raise ValueError(f"{what}: {len(new)} items here, {len(old)} stored")
    for i, (a, b) in enumerate(zip(new, old)):
        if a["vid"] != b["vid"] or a["ans"] != b["ans"]:
            raise ValueError(f"{what}: item {i} is another item in the stored file")
    off = sum(abs(a[k] - b[k]) > 1e-9 for a, b in zip(new, old) for k in ("cnn_mean", "cnn_max"))
    if off:
        raise ValueError(f"{what}: {off} stored cnn1d answers are not reproduced")
    return [{**a, **{k: b[k] for k in OLD}} for a, b in zip(new, old)]


def main():
    ap = argparse.ArgumentParser()
    for n in ("--data", "--models", "--old_g8", "--old_g9", "--idle"):
        ap.add_argument(n)
    ap.add_argument("--split", type=int, default=0, help="position of this split in the g9 run (0-4)")
    ap.add_argument("--n_idle", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--merge", nargs="+")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log = Log(os.path.join(args.out, "g10_cnn_gr.log"))
    log("START", f"g10 {'merge ' + str(len(args.merge)) + ' splits' if args.merge else 'CNN window GR, split ' + str(args.split)} -> {short(args.out, 60)}")
    lock = RunLock(os.path.join(args.out, "g10.lock"))
    if not lock.acquire():
        log("STOP", f"another g10 run holds {short(lock.path)}")
        return 2
    g8.MAIN = PAIRS
    names = {"a": "short clips", "b": "joined long videos", "c": "one exercise + idle runs"}
    try:
        t0 = time.time()
        need = [os.path.join(m, "results.json") for m in args.merge] if args.merge else \
            [args.data, args.idle, os.path.join(args.old_g8 or "", "results.json"), os.path.join(args.old_g9 or "", "results.json")] + \
            [os.path.join(args.models or "", f"seed{s}", "cnn1d.pt") for s in args.seeds]
        miss = [p for p in need if not p or not os.path.exists(p)]
        if miss:
            log("STOP", f"file missing: {short(miss[0])}")
            return 2
        res = {"args": vars(args), "scenes": {}}
        if args.merge:
            R = [json.load(open(f, encoding="utf-8")) for f in need]
            for sc in "abc":
                for r in R:
                    L = r["scenes"][sc]["lines"]
                    log("PROG", f"split {r['args']['split']} scene {sc}: " + "  ".join(f"{k} {L[k]:.3f}" for k in ("cnn_mean", "cnn_max", "gr_f4", "gr_w4", "gr_c4")))
                res["scenes"][sc] = g8.summarise([x for r in R for x in r["scenes"][sc]["rows"]], log, f"all splits, {names[sc]}")
            save_json(os.path.join(args.out, "results.json"), res)
            log("DONE", f"merged {len(R)} splits")
            return 0
        d = load_dataset(args.data)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        W = [g8.win(features(p, "norm")) for p in d["poses"]]
        W = [w.reshape(len(w), -1) for w in W]
        par = {k: sum(p.numel() for p in cbuild(k, W[0].shape[1], len(d["classes"])).parameters()) for k in ("free", "judge")}
        log("SETUP", f"classes {len(d['classes'])}  videos {len(W)}  windows {sum(map(len, W))}  params {par}  {device}  {gpu_status()}")
        g3_train.build = g8.build = cbuild  # only the window models; cnn1d is loaded through g4
        wm = g8.train_windows(d, W, args.seeds, device, log, args.out)
        idle, ivid = g9.load_idle(args.idle)
        o8 = json.load(open(need[2], encoding="utf-8"))["scenes"]
        o9 = json.load(open(need[3], encoding="utf-8"))["rows"]
        n_te = sum(s == "test" for s in d["split"])
        todo = {sc: (*build_items(d, sc, np.random.default_rng(0), 5), o8[sc]["rows"]) for sc in "ab"}
        todo["c"] = (*g9.make_items(d, idle, ivid, args.n_idle, 0, np.random.default_rng(100 + args.split)),
                     o9[args.split * n_te:(args.split + 1) * n_te])
        for sc, (S, items, old) in todo.items():
            rows = join(evaluate(d, S, items, args.models, wm, args.seeds, device), old, f"scene {sc}")
            res["scenes"][sc] = g8.summarise(rows, log, names[sc])
            res["scenes"][sc]["rows"] = rows
        save_json(os.path.join(args.out, "results.json"), res)
        log("DONE", f"CNN GR {len(args.seeds)} seeds in {fmt_time(time.time() - t0)}")
        return 0
    except Exception as e:
        log("FAIL", f"{type(e).__name__}: {e}")
        return 1
    finally:
        lock.release()
        log.close()


if __name__ == "__main__":
    sys.exit(main())
