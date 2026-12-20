"""g14: AGR, a DIAGNOSTIC that uses the answer (never a method): the 4 windows are searched for the true class only, then
the same judge answers over all options. Models of g10, nothing is trained.

lines : gr_c4 (the final GR, no answer), agr_c4 (4 windows of the true class),
        wrong_follow (control: the windows of a WRONG class; share of wrong classes the judge then answers).
        agr_c4 is only informative as far as it is above wrong_follow.
run   : g14 --data ds/dataset.npz --win <g10 out of this split> --split K --idle idle.npz --out OUT
merge : g14 --merge OUT0 OUT1 ... --out OUT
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
from g4_gr_eval import build_items, judge_pred  # noqa: E402
from g12_train_cnn_gr import load_win  # noqa: E402
from g13_span_gr import span_search  # noqa: E402

PAIRS = [("agr_c4", "gr_c4"), ("agr_c4", "wrong_follow")]
NAMES = {"c": "one exercise + idle runs", "b": "joined long videos", "a": "short clips"}


def evaluate(S, items, win_dir, classes, seeds, device):
    rows = [defaultdict(list) for _ in items]
    for seed in seeds:
        wm, last = load_win(win_dir, seed, classes, device), None
        for it, (sid, ans, opts, seg) in enumerate(items):
            with torch.no_grad():
                if sid != last:
                    last, w = sid, g8.win(features(S[sid]["pose"], "norm"))
                    FW = torch.tensor(w.reshape(len(w), -1), device=device)
                    E = wm["free"].enc(FW)
                a, (s0, s1, _), r = opts.index(ans), S[sid]["segs"][seg], rows[it]
                inside = lambda g: sum(s0 <= i * g8.STRIDE + g8.LEN // 2 < s1 for i in g)  # noqa: E731
                _, g, _ = span_search(wm["free"], E, opts, 0)
                r["gr_c4"].append(int(judge_pred(wm["judge"], FW, g, opts) == a))
                r["in_gr_c4"].append(inside(g))
                follow = []
                for k, o in enumerate(opts):
                    _, g, _ = span_search(wm["free"], E, [o], 0)
                    hit = int(judge_pred(wm["judge"], FW, g, opts) == k)
                    if k == a:
                        r["agr_c4"].append(hit)
                        r["in_agr_c4"].append(inside(g))
                    else:
                        follow.append(hit)
                r["wrong_follow"].append(float(np.mean(follow)))
    return [{"vid": S[sid]["vid"].split("+")[seg], "ans": ans, **{k: float(np.mean(v)) for k, v in r.items()}}
            for (sid, ans, opts, seg), r in zip(items, rows)]


def main():
    ap = argparse.ArgumentParser()
    for n in ("--data", "--win", "--idle"):
        ap.add_argument(n)
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--n_idle", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--merge", nargs="+")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log = Log(os.path.join(args.out, "g14_agr.log"))
    log("START", f"g14 AGR diagnostic (uses the answer), {'merge' if args.merge else 'split ' + str(args.split)} -> {short(args.out, 60)}")
    lock = RunLock(os.path.join(args.out, "g14.lock"))
    if not lock.acquire():
        log("STOP", f"another g14 run holds {short(lock.path)}")
        return 2
    g8.MAIN = PAIRS
    try:
        t0 = time.time()
        if args.merge:
            R = [json.load(open(os.path.join(m, "results.json"), encoding="utf-8")) for m in args.merge]
            save_json(os.path.join(args.out, "results.json"), {"args": vars(args), "scenes": {
                sc: g8.summarise([x for r in R for x in r["scenes"][sc]["rows"]], log, f"all splits, {NAMES[sc]}") for sc in NAMES}})
            log("DONE", f"merged {len(R)} splits")
            return 0
        need = [args.data, args.idle, os.path.join(args.win or "", "results.json")]
        miss = [p for p in need if not p or not os.path.exists(p)]
        if miss:
            log("STOP", f"file missing: {short(miss[0] or 'argument')}")
            return 2
        d, device = load_dataset(args.data), torch.device("cuda" if torch.cuda.is_available() else "cpu")
        idle, ivid = g9.load_idle(args.idle)
        log("SETUP", f"classes {len(d['classes'])}  seeds {args.seeds}  {device}  {gpu_status()}")
        old = json.load(open(need[2], encoding="utf-8"))["scenes"]
        res = {"args": vars(args), "scenes": {}}
        for sc in NAMES:
            S, items = g9.make_items(d, idle, ivid, args.n_idle, 0, np.random.default_rng(100 + args.split)) if sc == "c" else \
                build_items(d, sc, np.random.default_rng(0), 5)
            rows, o = evaluate(S, items, args.win, d["classes"], args.seeds, device), old[sc]["rows"]
            off = sum(x["vid"] != y["vid"] or x["ans"] != y["ans"] or abs(x["gr_c4"] - y["gr_c4"]) > 1e-9 for x, y in zip(rows, o))
            if len(rows) != len(o) or off:
                raise ValueError(f"scene {sc}: {off} of {len(o)} stored rows are not reproduced")
            res["scenes"][sc] = g8.summarise(rows, log, NAMES[sc])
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
