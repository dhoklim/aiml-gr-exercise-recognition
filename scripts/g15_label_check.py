"""g15: find wrong labels. Every clip is judged by models that never saw it (5-fold); suspicion = 1 - p(its given label).

rep 0..R-1 : --rate of the labels are replaced by another class (known errors; they stay wrong in train and val too).
clean reps : the labels as they are, new folds each time -> the list a person must re-watch. A flag is NOT proof.
lines      : gr (final GR: search + judge), uni (4 even windows, same judge), base_mean / base_max (course MLP),
             cnn_mean / cnn_max (1D CNN). Same suspicion rule for all; softmax over all classes, mean over the seeds.

run   : g15 --data ds/dataset.npz --out OUT [--shard i --shards n]     one json per repetition, finished ones are kept
merge : g15 --data ds/dataset.npz --out OUT --merge
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g3_train  # noqa: E402
import g8_window_gr as g8  # noqa: E402
from g10_cnn_gr import cbuild  # noqa: E402
from g4_gr_eval import set_logits, stepwise, uniform_idx  # noqa: E402
from g_common import Log, RunLock, features, fmt_time, free_gb, gpu_status, load_dataset, save_json, short  # noqa: E402
from g_models import build  # noqa: E402

LINES = ["gr", "uni", "base_mean", "base_max", "cnn_mean", "cnn_max"]
FOLDS = 5


class TLog(Log):
    """Log whose lines start with the local time."""

    def __call__(self, key, msg):
        line = f"{time.strftime('%m-%d %H:%M:%S')} [{key:<5}] {msg}".encode("ascii", "replace").decode("ascii")[:160]
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def flip(y, C, rate, rng):
    """round(rate*n) labels replaced by another class. Returns (given labels, changed mask)."""
    g, bad = y.copy(), np.zeros(len(y), bool)
    for i in rng.choice(len(y), int(round(rate * len(y))), replace=False):
        g[i] = (y[i] + rng.integers(1, C)) % C
        bad[i] = True
    return g, bad


def group_label(g, group):
    """Groups (one filming session) and the label most of their clips carry."""
    names, inv = np.unique(group, return_inverse=True)
    return inv, np.array([np.bincount(g[inv == k]).argmax() for k in range(len(names))])


def make_folds(g, rng, group=None):
    """Fold of every clip, stratified by the given label. With groups, a group is never split over two folds."""
    if group is not None:
        inv, lab = group_label(g, group)
        return make_folds(lab, rng)[inv]
    f = np.zeros(len(g), int)
    for c in np.unique(g):
        i = rng.permutation(np.flatnonzero(g == c))
        f[i] = (np.arange(len(i)) + rng.integers(FOLDS)) % FOLDS
    return f


def split_val(g, rest, rng, group=None):
    """15% of the remaining clips (groups) per given label choose the epoch."""
    if group is not None:
        inv, lab = group_label(g[rest], group[rest])
        _, va = split_val(lab, np.arange(len(lab)), rng)
        m = np.isin(inv, va)
        return rest[~m], rest[m]
    va = []
    for c in np.unique(g[rest]):
        i = rng.permutation(rest[g[rest] == c])
        va += i[:max(1, int(round(0.15 * len(i))))].tolist() if len(i) > 1 else []
    return np.setdiff1d(rest, va), np.array(sorted(va))


def fit(kind, tr, va, dim, C, batch, seed, device, epochs=30):
    tr, va = [t.to(device) for t in tr], [t.to(device) for t in va]
    torch.manual_seed(seed)
    state, best, _ = g3_train.train_one(kind, tr, va, dim, C, {"batch": batch, "epochs": epochs, "lr": 1e-3}, device, lambda *a: None, None, kind)
    m = g3_train.build(kind, dim, C)
    m.load_state_dict(state)
    return m.to(device).eval()


def run_rep(d, RAW, NORM, g, rep_seed, seeds, device, only=range(FOLDS), epochs=30):
    """P[line] (n,C) out-of-fold probabilities, and the GR windows of each clip (one list per seed).
    only: the folds to train (the others stay zero; the random numbers are used up all the same)."""
    n, C, opts = len(g), len(d["classes"]), list(range(len(d["classes"])))
    rng = np.random.default_rng(rep_seed)
    gr = np.array(d["group"]) if len(set(d["group"])) < n else None  # None: every clip is its own group
    fold = make_folds(g, rng, gr)
    P = {k: np.zeros((n, C)) for k in LINES}
    picks = [[] for _ in range(n)]
    W = [w.reshape(len(w), -1) for w in NORM]
    for f in range(FOLDS):
        te = np.flatnonzero(fold == f)
        tr, va = split_val(g, np.flatnonzero(fold != f), rng, gr)
        if f not in only:
            continue
        batch = 128 if 16 * len(tr) // 50 >= 128 else 64
        for s in seeds:
            def wins(F, idx):
                return torch.tensor(np.concatenate([F[i] for i in idx])), torch.tensor(np.concatenate([[g[i]] * len(F[i]) for i in idx]), dtype=torch.long)
            M = {"baseline": fit("baseline", wins(RAW, tr), wins(RAW, va), 99, C, 16, s, device, epochs),
                 "cnn1d": fit("cnn1d", wins(NORM, tr), wins(NORM, va), 99, C, 64, s, device, epochs)}
            for kind, k in (("free", 0), ("judge", 4)):
                a = g3_train.make_sets(W, g, tr, 16, k, 1, g8.MIN_C, np.random.default_rng(s))
                b = g3_train.make_sets(W, g, va, 4, k, 1, g8.MIN_C, np.random.default_rng(1000 + s))
                M[kind] = fit(kind, a, b, W[0].shape[1], C, batch, s, device, epochs)
            with torch.no_grad():
                for i in te:
                    for ln, m, F in (("base", M["baseline"], RAW), ("cnn", M["cnn1d"], NORM)):
                        p = torch.softmax(m(torch.tensor(F[i], device=device)), -1).cpu().numpy().astype(float)
                        P[ln + "_mean"][i] += p.mean(0) / len(seeds)
                        P[ln + "_max"][i] += p.max(0) / p.max(0).sum() / len(seeds)
                    FW = torch.tensor(W[i], device=device)
                    sets, sc = stepwise(M["free"], FW, torch.arange(len(FW), device=device) * g8.STRIDE, opts, g8.LEN, mode="all")
                    pick = sets[int(sc.argmax())].tolist()
                    picks[i].append(pick)
                    for ln, q in (("gr", pick), ("uni", uniform_idx(0, len(FW)))):
                        X = FW[torch.tensor(sorted(q), device=device)][None]
                        p = torch.softmax(set_logits(M["judge"], X, torch.tensor([4], device=device)), -1)[0]
                        P[ln][i] += p.cpu().numpy().astype(float) / len(seeds)
    return P, picks, fold


def metrics(s, bad, w=None):
    """s suspicion, bad mask, w integer clip weights (bootstrap). Ties: changed and unchanged share the rank (mean order)."""
    if w is not None:
        s, bad = np.repeat(s, w), np.repeat(bad, w)
    k = int(bad.sum())
    if k == 0 or k == len(bad):
        return [np.nan] * 4
    o = np.lexsort((bad, -s))  # within a tie the wrong labels come last: never flattering
    b = bad[o]
    hit = np.cumsum(b)
    r = np.empty(len(s))
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    auc = (r[bad].sum() - k * (k + 1) / 2) / (k * (len(s) - k))
    top = int(round(0.2 * len(s)))
    return [hit[k - 1] / k, (hit[b] / (np.flatnonzero(b) + 1)).mean(), auc, hit[top - 1] / k]


def merge(d, args, log):
    R, K = [], []
    for name, n, dst in (("flip", args.reps, R), ("clean", args.clean, K)):
        for r in range(n):
            p = os.path.join(args.out, f"{name}_{r:02d}.json")
            if not os.path.exists(p):
                log("STOP", f"missing {short(p)}")
                return 2
            dst.append(json.load(open(p, encoding="utf-8")))
    y, names = d["labels"], ["P@k", "AP", "AUROC", "found in top 20%"]
    n = len(y)
    S = {ln: [1 - np.array(r["P"][ln])[np.arange(n), r["given"]] for r in R] for ln in LINES}
    bad = [np.array(r["bad"]) for r in R]
    M = {ln: np.array([metrics(S[ln][i], bad[i]) for i in range(len(R))]) for ln in LINES}  # (R,4)
    rng, (names_g, inv) = np.random.default_rng(0), np.unique(d["group"], return_inverse=True)
    ng = len(names_g)
    B = {ln: [] for ln in LINES}
    for _ in range(args.boot):
        w = np.bincount(rng.integers(0, ng, ng), minlength=ng)[inv]  # whole groups (filming sessions) are drawn
        for ln in LINES:
            B[ln].append(np.nanmean([metrics(S[ln][i], bad[i], w) for i in range(len(R))], 0))
    B = {ln: np.array(v) for ln, v in B.items()}
    res = {"args": vars(args), "lines": {}, "pairs": {}}
    log("PROG", f"{len(R)} repetitions, {int(bad[0].sum())} wrong labels among {n} clips ({ng} groups) each; +- = larger of group-bootstrap and repetition SE")
    log("PROG", f"{'line':<10}" + "".join(f"{x:>19}" for x in names))
    se = lambda m, b: np.maximum(m.std(0, ddof=1) / np.sqrt(len(m)), b.std(0, ddof=1))  # noqa: E731
    for ln in LINES:
        e = se(M[ln], B[ln])
        res["lines"][ln] = {x: [float(a), float(b)] for x, a, b in zip(names, M[ln].mean(0), e)}
        log("PROG", f"{ln:<10}" + "".join(f"{a:>10.3f} +-{b:.3f} " for a, b in zip(M[ln].mean(0), e)))
    for ln in LINES[1:]:
        D, e = M["gr"] - M[ln], se(M["gr"] - M[ln], B["gr"] - B[ln])
        res["pairs"][f"gr-{ln}"] = {x: [float(a), float(b)] for x, a, b in zip(names, D.mean(0), e)}
        v = ["higher" if a >= .03 and a > 2 * b else "lower" if a <= -.03 and -a > 2 * b else "no visible diff" for a, b in zip(D.mean(0), e)]
        log("PROG", f"gr - {ln:<10}" + " | ".join(f"{x} {a:+.3f}+-{b:.3f} {q}" for x, a, b, q in list(zip(names, D.mean(0), e, v))[:2]))
    # the labels as they are
    Pc = {ln: np.mean([np.array(r["P"][ln]) for r in K], 0) for ln in LINES}
    ans = np.array([np.array(r["P"]["gr"]).argmax(1) for r in K])
    log("STEP", f"original labels, {len(K)} fold assignments: accuracy " + "  ".join(f"{ln} {np.mean([np.array(r['P'][ln]).argmax(1) == y for r in K]):.3f}" for ln in LINES))
    s = 1 - Pc["gr"][np.arange(n), y]
    res["clean"] = []
    for i in np.argsort(-s, kind="stable"):
        res["clean"].append({"vid": d["vid"][i], "label": d["classes"][y[i]], "gr_answer": d["classes"][Pc["gr"][i].argmax()], "suspicion": float(s[i]),
                             "gr_disagrees": int((ans[:, i] != y[i]).sum()), "of": len(K), "mlp_answer": d["classes"][Pc["base_mean"][i].argmax()],
                             "cnn_answer": d["classes"][Pc["cnn_mean"][i].argmax()], "p_gr": [round(float(x), 4) for x in Pc["gr"][i]], "picks": K[0]["picks"][i][0]})
    flagged = [c for c in res["clean"] if c["gr_answer"] != c["label"]]
    for c in flagged[:30]:
        log("PROG", f"suspect {c['vid']:<34} label {c['label']:<14} gr {c['gr_answer']:<14} mlp {c['mlp_answer']:<14} susp {c['suspicion']:.3f} {c['gr_disagrees']}/{c['of']}")
    if len(flagged) > 30:
        log("PROG", f"{len(flagged) - 30} more suspects are in results.json")
    save_json(os.path.join(args.out, "results.json"), res)
    log("DONE", f"merged {len(R)} + {len(K)} repetitions, {len(flagged)} suspects -> {short(args.out, 60)}/results.json")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rate", type=float, default=0.1)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--clean", type=int, default=5)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tag = "merge" if args.merge else f"s{args.shard}of{args.shards}"
    log = TLog(os.path.join(args.out, f"g15_{tag}.log"))
    sha = hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:12]
    log("START", f"g15 label check {tag} (sha {sha}) {time.strftime('%Y-%m-%d')} local | seeds {args.seeds} -> {short(args.out, 50)}")
    lock = RunLock(os.path.join(args.out, f"g15_{tag}.lock"))
    if not lock.acquire():
        log("STOP", f"another run holds {short(lock.path)}")
        return 2
    try:
        if not os.path.exists(args.data):
            log("STOP", f"dataset not found: {short(args.data)}")
            return 2
        d = load_dataset(args.data)
        y, C = d["labels"], len(d["classes"])
        if args.merge:
            return merge(d, args, log)
        if free_gb(args.out) < 5:
            log("STOP", f"only {free_gb(args.out):.1f} GB free")
            return 2
        if abs(d["fps"] - 30) > 1e-6:
            log("STOP", f"the windows are 1 s at 30 fps, this dataset has {d['fps']} fps")
            return 2
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        RAW, NORM = ([g8.win(features(p, k)) for p in d["poses"]] for k in ("raw", "norm"))
        g3_train.build = lambda kind, dim, c: (cbuild if kind in ("free", "judge") else build)(kind, dim, c)
        g3_train.gpu_status = lambda: ""  # train_one writes no lines here; skip its nvidia-smi calls
        jobs = [("clean", r) for r in range(args.clean)] + [("flip", r) for r in range(args.reps)]
        jobs = jobs[args.shard::args.shards]
        log("SETUP", f"clips {len(y)} classes {C} | {len(jobs)} reps x {FOLDS} folds x {len(args.seeds)} seeds x 4 models | rate {args.rate} | {device} {gpu_status()}")
        t0, done = time.time(), 0
        for name, r in jobs:
            p = os.path.join(args.out, f"{name}_{r:02d}.json")
            if os.path.exists(p):
                log("SKIP", f"{name}_{r:02d} is finished")
                continue
            g, bad = flip(y, C, args.rate if name == "flip" else 0.0, np.random.default_rng(5000 + r))
            P, picks, fold = run_rep(d, RAW, NORM, g, 7000 + r if name == "flip" else 9000 + r, args.seeds, device)
            save_json(p, {"given": g.tolist(), "bad": bad.tolist(), "fold": fold.tolist(), "picks": picks, "P": {k: v.tolist() for k, v in P.items()}})
            done += 1
            el = time.time() - t0
            acc = "  ".join(f"{ln} {(P[ln].argmax(1) == y).mean():.3f}" for ln in ("gr", "base_mean", "cnn_mean"))
            log("PROG", f"{name}_{r:02d} | {done}/{len(jobs)} reps | {fmt_time(el)} eta {fmt_time(el / done * (len(jobs) - done))} | true-label acc {acc} | {gpu_status()}")
        log("DONE", f"{done} repetitions in {fmt_time(time.time() - t0)}")
        return 0
    except Exception as e:
        log("FAIL", f"{type(e).__name__}: {e}")
        raise
    finally:
        lock.release()
        log.close()


if __name__ == "__main__":
    sys.exit(main())
