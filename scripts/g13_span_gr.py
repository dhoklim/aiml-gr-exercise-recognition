"""g13: GR whose 4 windows must come from ONE contiguous stretch of the video (no training; models of g10).

one change : for every option and every stretch of W windows the same greedy 1 -> 4 search runs inside the stretch; the
             best (stretch, option) wins and the same judge reads its 4 windows. W = 0: the whole video = the g10 method.
fair lines : base_span / cnn_span = per option the stretch of W windows with the highest mean probability (W = 1: best window).
choice of W: per split, on "one exercise + idle runs" items made of VALIDATION clips and idle videos of half A. The test
             items are computed only with the chosen W: the stored g9/g8 items, and new items with idle videos of half B.

run   : g13 --data ds/dataset.npz --models <g3 out> --win <g10 out of this split> --split K --idle idle.npz --out OUT
merge : g13 --merge OUT0 OUT1 ... --out OUT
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
import g8_window_gr as g8  # noqa: E402
import g9_one_exercise as g9  # noqa: E402
from g_common import Log, RunLock, features, fmt_time, gpu_status, load_dataset, save_json, short  # noqa: E402
from g4_gr_eval import build_items, judge_pred, load_models  # noqa: E402
from g12_train_cnn_gr import load_win  # noqa: E402

SPANS = (0, 13, 9, 7, 5, 4)  # windows per stretch; 0 = no limit. Ties go to the earlier one (the smaller change)
WIDTHS = (1, 4, 5, 7, 9, 13)  # for the averaged lines; ties go to the best window
PAIRS = [("gr_span", "gr_c4"), ("gr_span", "base_max"), ("gr_span", "cnn_max"), ("gr_span", "base_span"), ("gr_span", "cnn_span"),
         ("gr_span", "base_mean"), ("gr_c4", "base_max"), ("base_span", "base_max"), ("cnn_span", "cnn_max")]


def span_search(free, E, opts, W, gap=g8.MIN_C, K=4, chunk=200000):
    """E (N,128) window codes in time order. Greedy 1 -> K inside every stretch of W windows, all options at once.
    Inside a stretch: at least gap apart when possible, else only no repeats, else repeats (the stepwise rule).
    Returns the winner: option index, the K window indices in time order, its score."""
    N, O, dev = len(E), len(opts), E.device
    W = N if W <= 0 else min(W, N)
    st = torch.arange(N - W + 1, device=dev)
    S = len(st)
    cand = (st[:, None] + torch.arange(W, device=dev)[None]).repeat_interleave(O, 0)  # (R,W), row = stretch * O + option
    R, opt = S * O, torch.arange(O, device=dev).repeat(S)
    col = torch.tensor(opts, device=dev)
    sel = torch.zeros(R, 0, dtype=torch.long, device=dev)
    score = None
    for k in range(K):
        s = torch.empty(R, W, device=dev, dtype=E.dtype)
        step = max(1, chunk // W)
        for a in range(0, R, step):
            b = min(R, a + step)
            idx = torch.cat([sel[a:b, None, :].expand(b - a, W, k), cand[a:b, :, None]], 2).sort(2).values
            lp = torch.log_softmax(free.head(E[idx].sum(2).reshape((b - a) * W, -1) / (k + 1)), -1)[:, col].reshape(b - a, W, O)
            s[a:b] = lp.gather(2, opt[a:b, None, None].expand(b - a, W, 1))[..., 0]
        if k:
            dt = (cand[:, :, None] - sel[:, None, :]).abs()
            taken, bad = (dt == 0).any(2), (dt < gap).any(2)
            bad = torch.where(bad.all(1, keepdim=True), taken, bad)
            bad = torch.where(bad.all(1, keepdim=True), torch.zeros_like(bad), bad)
            s = s.masked_fill(bad, float("-inf"))
        j = s.argmax(1)
        score = s.gather(1, j[:, None])[:, 0]
        sel = torch.cat([sel, cand.gather(1, j[:, None])], 1).sort(1).values
    w = int(score.argmax())
    return int(opt[w]), sel[w].tolist(), float(score[w])


def span_mean(P, opts, W):
    """P (N,C). Per option the highest mean over W windows in a row; the option with the highest one."""
    W = min(W, len(P))
    v = np.lib.stride_tricks.sliding_window_view(P[:, opts].astype(np.float64), W, axis=0)  # no running sum: many values tie at 1.0
    return int(v.mean(-1).max(0).argmax())


def evaluate(S, items, models_dir, win_dir, classes, seeds, device, spans, widths):
    """spans / widths: {line name: W}. Returns one row per item, averaged over seeds."""
    rows = [defaultdict(list) for _ in items]
    for seed in seeds:
        M, wm, last = load_models(models_dir, seed, device), load_win(win_dir, seed, classes, device), None
        for it, (sid, ans, opts, seg) in enumerate(items):
            if sid != last:
                last, P = sid, {}
                with torch.no_grad():
                    for ln, kind in (("base", "baseline"), ("cnn", "cnn1d")):
                        w = g8.win(features(S[sid]["pose"], M[kind][1]["feat"]))
                        P[ln] = torch.softmax(M[kind][0](torch.tensor(w, device=device)), -1).cpu().numpy()
                    w = g8.win(features(S[sid]["pose"], "norm"))
                    FW = torch.tensor(w.reshape(len(w), -1), device=device)
                    E = wm["free"].enc(FW)
            a, (s0, s1, _) = opts.index(ans), S[sid]["segs"][seg]
            r = rows[it]
            for ln in P:
                r[f"{ln}_mean"].append(int(P[ln][:, opts].mean(0).argmax() == a))
            for ln, W in widths.items():
                r[ln].append(int(span_mean(P[ln.split("_")[0]], opts, W) == a))
            with torch.no_grad():
                for ln, W in spans.items():
                    _, g, _ = span_search(wm["free"], E, opts, W)
                    r[ln].append(int(judge_pred(wm["judge"], FW, g, opts) == a))
                    r[f"in_{ln}"].append(sum(s0 <= i * g8.STRIDE + g8.LEN // 2 < s1 for i in g))
    return [{"vid": S[sid]["vid"].split("+")[seg], "ans": ans, **{k: float(np.mean(v)) for k, v in r.items()}}
            for (sid, ans, opts, seg), r in zip(items, rows)]


def draw(d, part, idle, ivid, n_idle, reps, seed):
    """One-exercise items from the clips of one part of the split, reps draws of the idle runs."""
    q = {**d, "split": ["test" if s == part else "-" for s in d["split"]]}
    S, items = [], []
    for k in range(reps):
        s, it = g9.make_items(q, idle, ivid, n_idle, 0, np.random.default_rng(seed + k))
        items += [(i + len(S), *rest) for i, *rest in it]
        S += s
    return S, items


def main():
    ap = argparse.ArgumentParser()
    for n in ("--data", "--models", "--win", "--idle"):
        ap.add_argument(n)
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--n_idle", type=int, default=4)
    ap.add_argument("--val_items", type=int, default=250, help="at least this many validation items")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--merge", nargs="+")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log = Log(os.path.join(args.out, "g13_span_gr.log"))
    log("START", f"g13 {'merge ' + str(len(args.merge)) + ' splits' if args.merge else 'GR inside one stretch, split ' + str(args.split)} -> {short(args.out, 60)}")
    lock = RunLock(os.path.join(args.out, "g13.lock"))
    if not lock.acquire():
        log("STOP", f"another g13 run holds {short(lock.path)}")
        return 2
    g8.MAIN = PAIRS
    names = {"c": "one exercise + idle runs", "c2": "one exercise, idle videos of half B", "b": "joined long videos", "a": "short clips"}
    try:
        t0 = time.time()
        if args.merge:
            R = [json.load(open(os.path.join(m, "results.json"), encoding="utf-8")) for m in args.merge]
            for r in R:
                log("PROG", f"split {r['args']['split']} chosen on val: " + "  ".join(f"{k} {v}" for k, v in r["chosen"].items()))
            res = {"args": vars(args), "scenes": {sc: g8.summarise([x for r in R for x in r["scenes"][sc]["rows"]], log, f"all splits, {names[sc]}")
                                                  for sc in names}}
            save_json(os.path.join(args.out, "results.json"), res)
            log("DONE", f"merged {len(R)} splits")
            return 0
        need = [args.data, args.idle, os.path.join(args.win or "", "results.json")]
        miss = [p for p in need if not p or not os.path.exists(p)]
        if miss:
            log("STOP", f"file missing: {short(miss[0] or 'argument')}")
            return 2
        d, device = load_dataset(args.data), torch.device("cuda" if torch.cuda.is_available() else "cpu")
        idle, ivid = g9.load_idle(args.idle)
        vids = sorted(set(ivid))
        A = set(np.random.default_rng(7).permutation(vids)[:len(vids) // 2].tolist())
        half = {h: [i for i, v in enumerate(ivid) if (v in A) == (h == "A")] for h in "AB"}
        pool = {h: ([idle[i] for i in half[h]], [ivid[i] for i in half[h]]) for h in "AB"}
        n_val = sum(s == "val" for s in d["split"])
        log("SETUP", f"classes {len(d['classes'])}  val clips {n_val}  idle runs A {len(half['A'])} B {len(half['B'])}  {device}  {gpu_status()}")
        S, items = draw(d, "val", *pool["A"], args.n_idle, -(-args.val_items // n_val), 500 + args.split)
        rows = evaluate(S, items, args.models, args.win, d["classes"], args.seeds, device, {f"gr_{W}": W for W in SPANS},
                        {f"{m}_{W}": W for m in ("base", "cnn") for W in WIDTHS})
        val = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("vid", "ans")}
        pick = lambda m, Ws: max(Ws, key=lambda W: val[f"{m}_{W}"])  # noqa: E731  (max keeps the first of equals)
        ch = {"gr_span": pick("gr", SPANS), "base_span": pick("base", WIDTHS), "cnn_span": pick("cnn", WIDTHS)}
        for m, Ws in (("gr", SPANS), ("base", WIDTHS), ("cnn", WIDTHS)):
            log("PROG", f"val {len(items)} items  {m:<4} " + "  ".join(f"W{W} {val[f'{m}_{W}']:.3f}" for W in Ws))
        log("SETUP", "chosen on val: " + "  ".join(f"{k} {v}" for k, v in ch.items()))
        old = json.load(open(need[2], encoding="utf-8"))["scenes"]
        todo = {"c": g9.make_items(d, idle, ivid, args.n_idle, 0, np.random.default_rng(100 + args.split)),
                "c2": draw(d, "test", *pool["B"], args.n_idle, 3, 900 + 10 * args.split),
                "b": build_items(d, "b", np.random.default_rng(0), 5), "a": build_items(d, "a", np.random.default_rng(0), 5)}
        res = {"args": vars(args), "val": val, "chosen": ch, "scenes": {}}
        for sc, (S, items) in todo.items():
            rows = evaluate(S, items, args.models, args.win, d["classes"], args.seeds, device, {"gr_c4": 0, "gr_span": ch["gr_span"]},
                            {"base_max": 1, "cnn_max": 1, "base_span": ch["base_span"], "cnn_span": ch["cnn_span"]})
            if sc in old:  # the stored g10 rows must come out again
                o = old[sc]["rows"]
                off = sum(x["vid"] != y["vid"] or x["ans"] != y["ans"] or any(abs(x[k] - y[k]) > 1e-9 for k in ("gr_c4", "base_mean", "base_max", "cnn_mean", "cnn_max", "in_gr_c4"))
                          for x, y in zip(rows, o))
                if len(rows) != len(o) or off:
                    raise ValueError(f"scene {sc}: {off} of {len(o)} stored rows are not reproduced")
                log("PROG", f"scene {sc}: all {len(o)} stored rows reproduced")
            res["scenes"][sc] = g8.summarise(rows, log, names[sc])
            res["scenes"][sc]["rows"] = rows
        save_json(os.path.join(args.out, "results.json"), res)
        log("DONE", f"split {args.split} in {fmt_time(time.time() - t0)}")
        return 0
    except Exception as e:
        log("FAIL", f"{type(e).__name__}: {e}")
        return 1
    finally:
        lock.release()
        log.close()


if __name__ == "__main__":
    sys.exit(main())
