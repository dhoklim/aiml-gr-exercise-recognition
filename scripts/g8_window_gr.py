"""g8: GR that selects 1-second windows instead of single frames (one change: the unit).

unit    : window = 30 frames, stride 15 (the course window); 4 windows per option, not overlapping when possible.
models  : the same search (free) and judge networks as g3, one input = one window (30 x D numbers). Trained here.
score   : softmax over ALL classes for every line, baseline included (the course p4 rule), then the options.
lines   : base_mean, base_max (best window), cnn_mean, cnn_max, uni_f4 / gr_f4 (frames, models from g3),
          uni_w4 / gr_w4 (windows), base_top4 (no search model: per option the 4 best baseline windows, averaged).

run   : g8 --data ds/dataset.npz --models <g3 out> --out OUT
merge : g8 --merge OUT0 OUT1 ... --out OUT   (several splits; +- = standard error over answer clips)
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
from g_common import (Log, RunLock, features, fmt_time, gpu_status, load_dataset, save_json, short, windows)  # noqa: E402
from g_models import build  # noqa: E402
from g3_train import make_sets, probe_batch, train_one  # noqa: E402
from g4_gr_eval import build_items, judge_pred, load_models, stepwise, uniform_idx, verdict  # noqa: E402

LEN, STRIDE = 30, 15
MIN_C = LEN // STRIDE  # windows this many steps apart do not overlap
MAIN = [("gr_w4", "gr_f4"), ("gr_w4", "base_mean"), ("gr_w4", "base_max"), ("gr_w4", "uni_w4"), ("gr_w4", "base_top4"),
        ("gr_w4", "cnn_max"), ("base_max", "base_mean"), ("gr_f4", "base_mean"), ("gr_f4", "uni_f4")]


def win(feat):
    w = windows(feat, LEN, STRIDE)
    if len(w) == 0:
        w = np.concatenate([feat, np.repeat(feat[-1:], LEN - len(feat), 0)])[None]
    return w


def top4(P, opts):
    """P (Nw,C) all-class probabilities. Per option the 4 best windows without overlap, averaged."""
    s = []
    for o in opts:
        pick = []
        for i in np.argsort(-P[:, o], kind="stable"):
            if all(abs(i - j) >= MIN_C for j in pick):
                pick.append(i)
            if len(pick) == 4:
                break
        s.append(P[pick, o].mean())
    return int(np.argmax(s))


def train_windows(d, W, seeds, device, log, out):
    """W: list of (Nw, LEN*D). Returns {seed: {free, judge}}."""
    idx = {s: [i for i, v in enumerate(d["split"]) if v == s] for s in ("train", "val")}
    C, dim, models, chosen = len(d["classes"]), W[0].shape[1], {}, {}
    for seed in seeds:
        models[seed] = {}
        for kind in ("free", "judge"):
            rng = np.random.default_rng(seed)
            fixed = 4 if kind == "judge" else 0
            tr = make_sets(W, d["labels"], idx["train"], 16, fixed, 1, MIN_C, rng)
            va = make_sets(W, d["labels"], idx["val"], 4, fixed, 1, MIN_C, np.random.default_rng(1000 + seed))
            if kind not in chosen:
                chosen[kind], cap = probe_batch(kind, dim, C, tr, device, log)
                log("SETUP", f"window {kind}: batch {chosen[kind]} chosen by probe (cap {cap})")
            torch.manual_seed(seed)
            cfg = {"batch": chosen[kind], "epochs": 30, "lr": 1e-3}
            state, best, _ = train_one(kind, tr, va, dim, C, cfg, device, log, None, f"s{seed}/w-{kind}")
            m = build(kind, dim, C)
            m.load_state_dict(state)
            models[seed][kind] = m.to(device).eval()
            os.makedirs(os.path.join(out, f"seed{seed}"), exist_ok=True)
            torch.save({"state": state, "kind": kind, "dim": dim, "classes": d["classes"], "cfg": cfg, "val_acc": best,
                        "unit": "window"}, os.path.join(out, f"seed{seed}", f"win_{kind}.pt"))
    return models


def evaluate(d, scene, models_dir, wmodels, feat, seeds, device):
    sessions, items = build_items(d, scene, np.random.default_rng(0), 5)
    fps, rows = d["fps"], [defaultdict(list) for _ in items]
    for seed in seeds:
        M, sid_c = load_models(models_dir, seed, device), None
        step = max(1, int(round(fps / M["free"][1]["cand_fps"])))
        gap_f = int(round(M["free"][1]["gap_s"] * fps))
        for it, (sid, ans, opts, seg) in enumerate(items):
            S = sessions[sid]
            if sid != sid_c:
                sid_c, pose = sid, S["pose"]
                fk = M["free"][1]["feat"]
                F = torch.tensor(features(pose, fk), device=device)
                P = {}
                with torch.no_grad():
                    for ln, kind in (("base", "baseline"), ("cnn", "cnn1d")):
                        w = win(features(pose, M[kind][1]["feat"]))
                        P[ln] = torch.softmax(M[kind][0](torch.tensor(w, device=device)), -1).cpu().numpy()
                w = win(features(pose, feat))
                FW = torch.tensor(w.reshape(len(w), -1), device=device)
                ct_f = torch.arange(0, len(pose), step, device=device)
                ct_w = torch.arange(len(w), device=device) * STRIDE
            a = opts.index(ans)
            s0, s1, _ = S["segs"][seg]
            with torch.no_grad():
                pr = {"base_mean": int(P["base"][:, opts].mean(0).argmax()), "base_max": int(P["base"][:, opts].max(0).argmax()),
                      "cnn_mean": int(P["cnn"][:, opts].mean(0).argmax()), "cnn_max": int(P["cnn"][:, opts].max(0).argmax()),
                      "base_top4": top4(P["base"], opts)}
                uf = uniform_idx(0, len(pose))
                sets, sc = stepwise(M["free"][0], F[ct_f], ct_f, opts, gap_f, mode="all")
                gf = ct_f[sets[int(sc.argmax())]].tolist()
                uw = uniform_idx(0, len(FW))
                sets, sc = stepwise(wmodels[seed]["free"], FW, ct_w, opts, LEN, mode="all")
                gw = sets[int(sc.argmax())].tolist()
                pr["uni_f4"], pr["gr_f4"] = judge_pred(M["judge"][0], F, uf, opts), judge_pred(M["judge"][0], F, gf, opts)
                pr["uni_w4"] = judge_pred(wmodels[seed]["judge"], FW, uw, opts)
                pr["gr_w4"] = judge_pred(wmodels[seed]["judge"], FW, gw, opts)
            for ln, p in pr.items():
                rows[it][ln].append(int(p == a))
            rows[it]["in_gr_w4"].append(sum(s0 <= i * STRIDE + LEN // 2 < s1 for i in gw))
            rows[it]["in_uni_w4"].append(sum(s0 <= i * STRIDE + LEN // 2 < s1 for i in uw))
    out = []
    for (sid, ans, opts, seg), r in zip(items, rows):
        vid = sessions[sid]["vid"].split("+")[seg]
        out.append({"vid": vid, "ans": ans, **{k: float(np.mean(v)) for k, v in r.items()}})
    return out


def summarise(rows, log, title):
    """Differences: averaged per answer clip first (a clip can be tested in several splits), then over clips."""
    res = {"n_items": len(rows), "n_clips": len({r["vid"] for r in rows}), "lines": {}, "paired": {}}
    log("STEP", f"{title}: {res['n_items']} items, {res['n_clips']} answer clips")
    for ln in [k for k in rows[0] if k not in ("vid", "ans", "split")]:
        res["lines"][ln] = float(np.mean([r[ln] for r in rows]))
    log("PROG", "  ".join(f"{k} {v:.3f}" for k, v in res["lines"].items() if not k.startswith("in_"))[:150])
    log("PROG", "windows inside the answer clip (of 4): " + "  ".join(f"{k[3:]} {v:.2f}" for k, v in res["lines"].items() if k.startswith("in_")))
    for x, y in MAIN:
        by = defaultdict(list)
        for r in rows:
            by[r["vid"]].append(r[x] - r[y])
        c = np.array([np.mean(v) for v in by.values()])
        m, se = float(np.mean([r[x] - r[y] for r in rows])), float(c.std(ddof=1) / np.sqrt(len(c)))
        res["paired"][f"{x} - {y}"] = {"mean": m, "sem": se, "verdict": verdict(m, se)}
        log("PROG", f"{x + ' - ' + y:<24} {m:+.3f} +- {se:.3f}  {verdict(m, se)}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--models", help="g3 output trained on the same --data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--feat", choices=["norm", "raw"], default="norm", help="features of the window models")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--merge", nargs="+")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log = Log(os.path.join(args.out, "g8_window_gr.log"))
    log("START", f"g8 {'merge ' + str(len(args.merge)) + ' splits' if args.merge else 'window GR feat ' + args.feat} -> {short(args.out, 60)}")
    lock = RunLock(os.path.join(args.out, "g8.lock"))
    if not lock.acquire():
        log("STOP", f"another g8 run holds {short(lock.path)}")
        return 2
    try:
        t0 = time.time()
        if args.merge:
            files = [os.path.join(m, "results.json") for m in args.merge]
            miss = [f for f in files if not os.path.exists(f)]
            if miss:
                log("STOP", f"result missing: {short(miss[0])}")
                return 2
            R = [json.load(open(f, encoding="utf-8")) for f in files]
            if len({json.dumps(r["classes"]) + r["args"]["feat"] for r in R}) > 1:
                log("STOP", "the runs differ in classes or --feat")
                return 2
            res = {"args": vars(args), "classes": R[0]["classes"], "scenes": {}}
            for sc in "ab":
                for i, r in enumerate(R):
                    L = r["scenes"][sc]["lines"]
                    log("PROG", f"split {i} scene {sc}: " + "  ".join(f"{k} {L[k]:.3f}" for k in ("base_mean", "base_max", "gr_f4", "gr_w4")))
                res["scenes"][sc] = summarise([x for r in R for x in r["scenes"][sc]["rows"]], log, f"all splits, scene {sc}")
            save_json(os.path.join(args.out, "results.json"), res)
            log("DONE", f"merged {len(R)} splits")
            return 0
        if not args.data or not os.path.exists(args.data):
            log("STOP", f"dataset not found: {short(args.data)}")
            return 2
        d = load_dataset(args.data)
        for s in args.seeds:
            p = os.path.join(args.models or "", f"seed{s}", "judge.pt")
            if not os.path.exists(p):
                log("STOP", f"model missing: {short(p)}")
                return 2
            if list(torch.load(p, map_location="cpu", weights_only=True)["classes"]) != list(d["classes"]):
                log("STOP", "the g3 models have other classes than --data")
                return 2
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        W = [win(features(p, args.feat)) for p in d["poses"]]
        W = [w.reshape(len(w), -1) for w in W]
        log("SETUP", f"classes {len(d['classes'])}  videos {len(W)}  windows {sum(map(len, W))}  device {device}  {gpu_status()}")
        wm = train_windows(d, W, args.seeds, device, log, args.out)
        res = {"args": vars(args), "classes": d["classes"], "scenes": {}}
        for sc in "ab":
            rows = evaluate(d, sc, args.models, wm, args.feat, args.seeds, device)
            res["scenes"][sc] = summarise(rows, log, f"scene {sc}")
            res["scenes"][sc]["rows"] = rows
        save_json(os.path.join(args.out, "results.json"), res)
        log("DONE", f"window GR {len(args.seeds)} seeds in {fmt_time(time.time() - t0)}")
        return 0
    except Exception as e:
        log("FAIL", f"{type(e).__name__}: {e}")
        return 1
    finally:
        lock.release()
        log.close()


if __name__ == "__main__":
    sys.exit(main())
