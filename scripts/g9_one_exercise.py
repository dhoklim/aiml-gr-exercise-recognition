"""g9: "which exercise am I doing?" - one exercise clip hidden between non-exercise runs (no training).
Every test clip of every split gives one video: the clip + --n_idle runs from idle.npz (g9a), random order.
Options: all classes (--n_opt 0) or the answer + n-1 random classes. Scoring and lines as in g8."""
import argparse
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g8_window_gr as g8  # noqa: E402
from g_common import Log, RunLock, fmt_time, load_dataset, save_json, short  # noqa: E402
from g_models import build  # noqa: E402

PAIRS = [("gr_f4", "base_mean"), ("gr_f4", "cnn_mean"), ("gr_f4", "base_max"), ("gr_f4", "cnn_max"), ("gr_f4", "uni_f4"),
         ("gr_w4", "base_mean"), ("gr_w4", "gr_f4"), ("base_max", "base_mean"), ("cnn_max", "cnn_mean"), ("cnn_max", "base_max")]


def load_idle(path):
    z = np.load(path, allow_pickle=False)
    o = z["offsets"]
    return [z["poses"][o[i]:o[i + 1]].astype(np.float32) for i in range(len(o) - 1)], [str(v).replace("+", "_") for v in z["vid"]]


def make_items(d, idle, ivid, n_idle, n_opt, rng):
    C, sessions, items = len(d["classes"]), [], []
    for i in [i for i, s in enumerate(d["split"]) if s == "test"]:
        lab = int(d["labels"][i])
        pos = int(rng.integers(0, n_idle + 1))
        pick = list(rng.choice(len(idle), n_idle, replace=False))
        parts = [(idle[j], -1, ivid[j]) for j in pick]
        parts.insert(pos, (d["poses"][i], lab, d["vid"][i].replace("+", "_")))
        segs, t = [], 0
        for p, c, _ in parts:
            segs.append((t, t + len(p), c))
            t += len(p)
        sessions.append({"pose": np.concatenate([p for p, _, _ in parts]), "segs": segs, "vid": "+".join(v for _, _, v in parts)})
        opts = list(range(C))
        if n_opt:
            opts = [lab] + [int(x) for x in rng.choice([c for c in range(C) if c != lab], n_opt - 1, replace=False)]
            rng.shuffle(opts)
        items.append((len(sessions) - 1, lab, [int(x) for x in opts], pos))
    return sessions, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idle", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="dataset.npz,g3 models,g8 output - one triple per split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_idle", type=int, default=4)
    ap.add_argument("--n_opt", type=int, default=0)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log = Log(os.path.join(args.out, "g9.log"))
    log("START", f"g9 one exercise + {args.n_idle} idle runs, options {args.n_opt or 'all'}, {len(args.runs)} splits -> {short(args.out, 50)}")
    lock = RunLock(os.path.join(args.out, "g9.lock"))
    if not lock.acquire():
        log("STOP", "another g9 run holds the lock")
        return 2
    try:
        t0, rows, dev = time.time(), [], torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not os.path.exists(args.idle):
            log("STOP", f"idle file not found: {short(args.idle)}")
            return 2
        idle, ivid = load_idle(args.idle)
        for k, r in enumerate(args.runs):
            ds, md, wd = r.split(",")
            d = load_dataset(ds)
            wm = {}
            for s in args.seeds:
                wm[s] = {}
                for kind in ("free", "judge"):
                    ck = torch.load(os.path.join(wd, f"seed{s}", f"win_{kind}.pt"), map_location="cpu", weights_only=True)
                    if list(ck["classes"]) != list(d["classes"]):
                        log("STOP", f"classes differ: {short(wd)}")
                        return 2
                    m = build(kind, ck["dim"], len(ck["classes"]))
                    m.load_state_dict(ck["state"])
                    wm[s][kind] = m.to(dev).eval()
            S, items = make_items(d, idle, ivid, args.n_idle, args.n_opt, np.random.default_rng(100 + k))
            g8.build_items = lambda *a, S=S, items=items: (S, items)  # g8.evaluate asks for its items here
            q = g8.evaluate(d, "idle", md, wm, "norm", args.seeds, dev)
            rows += q
            log("PROG", f"split {k}: " + "  ".join(f"{n} {np.mean([x[n] for x in q]):.3f}" for n in ("base_mean", "base_max", "cnn_mean", "cnn_max", "gr_f4", "gr_w4")))
        g8.MAIN = PAIRS
        res = g8.summarise(rows, log, f"one exercise, {args.n_idle} idle runs, options {args.n_opt or 'all'}")
        save_json(os.path.join(args.out, "results.json"), {"args": vars(args), "res": res, "rows": rows})
        log("DONE", f"{len(rows)} items in {fmt_time(time.time() - t0)}")
        return 0
    except Exception as e:
        log("FAIL", f"{type(e).__name__}: {e}")
        return 1
    finally:
        lock.release()
        log.close()


if __name__ == "__main__":
    sys.exit(main())
