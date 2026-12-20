"""g4: GR at run time (no labels) and the comparison lines, on the test split.

Scene a: one test video = one item; options = all classes.
Scene b: a session = several exercises one after another; one item per class present in the session:
         options = that class + 3 classes absent from the session.
         Synthetic sessions (test videos of different classes joined) by default; real long videos with
         --sessions sessions.npz (from g2s_build_sessions.py). In a real session a class may appear in several
         segments: "frames in the answer clip" counts frames inside any segment of the answer class, evid4
         takes the longest one. A session with fewer than 3 absent classes gives no item (logged).

GR (per item): candidates on a --cand_fps grid; for each option, 4 greedy steps adding the candidate that
maximises log p(option | frames so far + candidate) (--score: softmax over all classes, default, or over the
options only), frames >= --gap_s apart;
the option with the highest final score wins; the judge reads the winner's 4 frames in time order.

Lines (what the judge or the full model is given):
  base_full    course baseline over all 30-frame windows, probabilities averaged     (course)
  cnn1d_full   my 1D CNN over all windows, averaged
  uniform4     4 evenly spaced frames -> judge
  gr_free4     stepwise GR with the count-free search model -> judge
  gr_fill4     stepwise GR with the slot-filling search model -> judge
  single4      one frame at a time: top 4 single-frame scores per option (free model) -> judge   (my addition)
  agr4         stepwise search for the true answer only -> judge     (my addition; diagnostic, uses the answer)
  evid4        4 evenly spaced frames inside the answer's clip -> judge   (scene b only; reference)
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
from g_common import (Log, RunLock, features, fmt_time, gpu_status, load_dataset, save_json, short,  # noqa: E402
                      windows)
from g_models import build  # noqa: E402

K = 4
LINES_A = ["base_full", "base_max", "cnn1d_full", "cnn1d_max", "uniform4", "gr_free4", "gr_fill4", "single4", "agr4"]
LINES_B = LINES_A + ["evid4"]
MAIN = ("gr_free4", "gr_fill4")


# ---------------------------------------------------------------------------------------------- models

def load_models(mdir, seed, device):
    out = {}
    for kind in ("baseline", "cnn1d", "free", "fill", "judge"):
        p = os.path.join(mdir, f"seed{seed}", f"{kind}.pt")
        ck = torch.load(p, map_location="cpu", weights_only=True)
        m = build(kind, ck["dim"], len(ck["classes"]))
        m.load_state_dict(ck["state"])
        out[kind] = (m.to(device).eval(), ck)
    return out


def set_logits(model, X, n):
    """X (B,k,D) -> logits (B,C); pads to 4 rows."""
    if X.shape[1] < K:
        X = torch.cat([X, X.new_zeros(X.shape[0], K - X.shape[1], X.shape[2])], 1)
    return model(X, n)


def opt_logp(logits, opts):
    return torch.log_softmax(logits[..., opts], -1)


def search_logp(logits, opts, mode):
    """Search score per option. options: softmax over the options only (re-normalised).
    all: softmax over every class, then the option columns (a frame that looks like another class scores low)."""
    if mode == "all":
        return torch.log_softmax(logits, -1)[..., opts]
    return opt_logp(logits, opts)


# ---------------------------------------------------------------------------------------------- selection

def stepwise(model, Fc, cand_t, opts, gap, only=None, mode="options"):
    """Greedy 1 -> K frames per option. Fc (Nc,D) candidate features, cand_t (Nc,) frame index.
    Returns sets (O,K) candidate indices sorted by time, and final scores (O,)."""
    dev = Fc.device
    O, Nc = len(opts), len(Fc)
    rows = [only] if only is not None else list(range(O))
    R = len(rows)
    sel = torch.zeros(R, 0, dtype=torch.long, device=dev)
    score = torch.zeros(R, device=dev)
    ar = torch.arange(Nc, device=dev)
    for k in range(K):
        idx = torch.cat([sel[:, None, :].expand(R, Nc, k), ar[None, :, None].expand(R, Nc, 1)], 2)
        idx = torch.sort(idx, 2).values  # time order (candidates are in time order)
        X = Fc[idx].reshape(R * Nc, k + 1, -1)
        n = torch.full((R * Nc,), k + 1, dtype=torch.long, device=dev)
        lp = search_logp(set_logits(model, X, n), opts, mode).reshape(R, Nc, O)
        s = lp[torch.arange(R, device=dev), :, torch.tensor(rows, device=dev)]  # (R,Nc)
        bad = torch.zeros(R, Nc, dtype=torch.bool, device=dev)
        if k:
            dt = (cand_t[None, :, None] - cand_t[sel][:, None, :]).abs()  # (R,Nc,k)
            taken = (ar[None, :, None] == sel[:, None, :]).any(2)
            near = (dt < gap).any(2)
            bad = taken | near
            # relax: if every candidate is near a chosen one, only forbid repeats; if all taken, allow repeats
            all_bad = bad.all(1, keepdim=True)
            bad = torch.where(all_bad, taken, bad)
            bad = torch.where(bad.all(1, keepdim=True), torch.zeros_like(bad), bad)
        s = s.masked_fill(bad, float("-inf"))
        best = s.argmax(1)
        score = s[torch.arange(R, device=dev), best]
        sel = torch.sort(torch.cat([sel, best[:, None]], 1), 1).values
    return sel, score


def single_top(model, Fc, cand_t, opts, gap, mode="options"):
    """Score every candidate alone per option; per option keep the top K at least gap apart; the winner is
    the option whose K-frame set scores highest."""
    dev = Fc.device
    O, Nc = len(opts), len(Fc)
    lp = search_logp(set_logits(model, Fc[:, None, :], torch.ones(Nc, dtype=torch.long, device=dev)), opts, mode)
    sets = []
    for o in range(O):
        order = torch.argsort(lp[:, o], descending=True).tolist()
        pick = []
        for c in order:
            if all(abs(int(cand_t[c]) - int(cand_t[p])) >= gap for p in pick):
                pick.append(c)
            if len(pick) == K:
                break
        for c in order:  # short video: fill without the gap
            if len(pick) == K:
                break
            if c not in pick:
                pick.append(c)
        while len(pick) < K:
            pick.append(pick[-1])
        sets.append(sorted(pick))
    sets = torch.tensor(sets, device=dev)
    X = Fc[sets]  # (O,K,D)
    lp4 = search_logp(set_logits(model, X, torch.full((O,), K, dtype=torch.long, device=dev)), opts, mode)
    return sets, lp4[torch.arange(O, device=dev), torch.arange(O, device=dev)]


def uniform_idx(start, end):
    L = end - start
    return [start + min(L - 1, int((i + 0.5) * L / K)) for i in range(K)]


def judge_pred(judge, F, frames, opts):
    X = F[torch.tensor(sorted(frames), device=F.device)][None]
    lp = opt_logp(set_logits(judge, X, torch.tensor([K], device=F.device)), opts)
    return int(lp.argmax(1))


def full_pred(model, feat_np, opts, device):
    """Whole-video answers of a window model: (mean of the window probabilities = the course p4 rule, best window).
    Softmax over all classes first, then the option columns, as in the GR search. Until 2026-12-16 the softmax was
    over the options only, which made these lines look much worse on long videos (0.478 instead of 0.812)."""
    w = windows(feat_np)
    if len(w) == 0:  # shorter than 30 frames: repeat the last frame (course p4 would stop here)
        pad = np.concatenate([feat_np, np.repeat(feat_np[-1:], 30 - len(feat_np), 0)])
        w = pad[None]
    with torch.no_grad():
        p = torch.softmax(model(torch.tensor(w, device=device)), -1)[:, opts]
    return int(p.mean(0).argmax()), int(p.max(0).values.argmax())


# ---------------------------------------------------------------------------------------------- items

def real_session_items(sessions, C, rng, all_options=False):
    """One item per class present in a real session; seg = the longest segment of that class.
    all_options: "which exercise is in this video?" over every class; each video must then hold exactly one class.
    Returns items and the number of (session, class) pairs skipped for lack of 3 absent classes."""
    items, skipped = [], 0
    for sid, S in enumerate(sessions):
        present = sorted({s[2] for s in S["segs"]})
        if all_options:
            if len(present) != 1:
                raise ValueError(f"--all_options needs one exercise per video; {S['vid']} has {len(present)}")
            seg = max(range(len(S["segs"])), key=lambda i: S["segs"][i][1] - S["segs"][i][0])
            items.append((sid, present[0], list(range(C)), seg))
            continue
        absent = [c for c in range(C) if c not in present]
        for lab in present:
            if len(absent) < 3:
                skipped += 1
                continue
            seg = max((i for i, s in enumerate(S["segs"]) if s[2] == lab), key=lambda i: S["segs"][i][1] - S["segs"][i][0])
            dis = list(rng.choice(absent, size=3, replace=False))
            opts = [lab] + [int(x) for x in dis]
            rng.shuffle(opts)
            items.append((sid, lab, [int(x) for x in opts], seg))
    return items, skipped


def answer_ranges(S, ans):
    return [(a, b) for a, b, lab in S["segs"] if lab == ans]


def build_items(d, scene, rng, session_clips, sessions_path=None, all_options=False):
    """Returns sessions: list of {pose, segs:[(start,end,label)], group}, and items: (session id, answer, opts, seg)."""
    C = len(d["classes"])
    te = [i for i, s in enumerate(d["split"]) if s == "test"]
    sessions, items = [], []
    if scene == "a":
        for i in te:
            p = d["poses"][i]
            sessions.append({"pose": p, "segs": [(0, len(p), int(d["labels"][i]))], "group": d["group"][i],
                             "vid": d["vid"][i]})
            items.append((len(sessions) - 1, int(d["labels"][i]), list(range(C)), 0))
        return sessions, items
    if sessions_path:
        from g2s_build_sessions import load_sessions
        classes, sessions = load_sessions(sessions_path)
        if classes != d["classes"]:
            raise ValueError("classes of --sessions differ from --data (build both with the same --classes file)")
        items, skipped = real_session_items(sessions, C, rng, all_options)
        for S in sessions:
            S["skipped_items"] = skipped
        return sessions, items
    n_clip = min(session_clips, C - 3)
    if n_clip < 1:
        raise ValueError(f"scene b needs at least 4 classes, have {C}")
    pool = defaultdict(list)
    for i in te:
        pool[int(d["labels"][i])].append(i)
    for v in pool.values():
        rng.shuffle(v)
    while True:
        avail = [c for c in pool if pool[c]]
        if len(avail) < n_clip:
            break
        cls = rng.choice(avail, size=n_clip, replace=False)
        parts = [pool[int(c)].pop() for c in cls]
        segs, t, poses = [], 0, []
        for i in parts:
            poses.append(d["poses"][i])
            segs.append((t, t + len(d["poses"][i]), int(d["labels"][i])))
            t += len(d["poses"][i])
        sessions.append({"pose": np.concatenate(poses), "segs": segs, "group": "+".join(d["group"][i] for i in parts),
                         "vid": "+".join(d["vid"][i] for i in parts)})
        present = {s[2] for s in segs}
        absent = [c for c in range(C) if c not in present]
        for si, (_, _, lab) in enumerate(segs):
            dis = list(rng.choice(absent, size=3, replace=False))
            opts = [lab] + [int(x) for x in dis]
            rng.shuffle(opts)
            items.append((len(sessions) - 1, lab, [int(x) for x in opts], si))
    return sessions, items


# ---------------------------------------------------------------------------------------------- stats

def paired(a, b):
    diff = np.asarray(a, float) - np.asarray(b, float)
    return float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else 0.0


def verdict(m, se, thr=0.03):
    return "better" if (m >= thr and m > 2 * se) else ("worse" if (m <= -thr and -m > 2 * se) else "no visible difference")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", required=True, help="output folder of g3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scene", choices=["a", "b", "both"], default="both")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--session_clips", type=int, default=5)
    ap.add_argument("--sessions", help="sessions.npz of real long videos (g2s); default = synthetic sessions")
    ap.add_argument("--all_options", action="store_true", help="real sessions with one exercise each: options = all classes")
    ap.add_argument("--win_models", help="output of g12 (or g10): adds the final GR, gr_c4, and uni_c4 (4 even windows)")
    ap.add_argument("--item_seed", type=int, default=0)
    ap.add_argument("--score", choices=["options", "all"], default="all",
                    help="search score: softmax over all classes (default, since 2026-12-03) or over the options only")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log = Log(os.path.join(args.out, "g4_eval.log"))
    log("START", f"g4 GR eval scene {args.scene} seeds {args.seeds} score {args.score} -> {short(args.out, 50)}")
    lock = RunLock(os.path.join(args.out, "g4.lock"))
    if not lock.acquire():
        log("STOP", f"another g4 run holds {short(lock.path)}; delete it only if no run is alive")
        return 2
    try:
        if args.all_options and not args.sessions:
            log("STOP", "--all_options is for --sessions (real long videos with one exercise each)")
            return 2
        for s in args.seeds:
            for kind in ("baseline", "cnn1d", "free", "fill", "judge"):
                p = os.path.join(args.models, f"seed{s}", f"{kind}.pt")
                if not os.path.exists(p):
                    log("STOP", f"model missing: {short(p)}")
                    return 2
        d = load_dataset(args.data)
        C, fps = len(d["classes"]), d["fps"]
        for s in args.seeds:
            ck = torch.load(os.path.join(args.models, f"seed{s}", "judge.pt"), map_location="cpu", weights_only=True)
            if list(ck["classes"]) != list(d["classes"]):
                log("STOP", f"classes of the seed {s} models differ from --data (same --classes file for g2 and g2s)")
                return 2
        if args.sessions and not os.path.exists(args.sessions):
            log("STOP", f"sessions file not found: {short(args.sessions)}")
            return 2
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.win_models:
            from g12_train_cnn_gr import gr_windows, load_win
            for s in args.seeds:
                load_win(args.win_models, s, d["classes"], device)  # stops here, not after the first lines
        scenes = ["a", "b"] if args.scene == "both" else [args.scene]
        results = {"args": vars(args), "classes": d["classes"], "scenes": {}}
        t_all = time.time()
        for scene in scenes:
            rng = np.random.default_rng(args.item_seed)
            sessions, items = build_items(d, scene, rng, args.session_clips, args.sessions if scene == "b" else None, args.all_options)
            lines = (LINES_A if scene == "a" else LINES_B) + (["uni_c4", "gr_c4"] if args.win_models else [])
            kind = "real" if (scene == "b" and args.sessions) else ("synthetic" if scene == "b" else "test videos")
            log("SETUP", f"scene {scene} ({kind}): {len(sessions)} videos/sessions, {len(items)} items, options "
                f"{len(items[0][2]) if items else 0}, device {device}")
            if sessions and sessions[0].get("skipped_items"):
                log("WARN", f"scene b: {sessions[0]['skipped_items']} (session, class) pairs skipped: fewer than 3 absent classes")
            if not items:
                log("STOP", f"scene {scene}: no item (too few test videos)")
                return 2
            correct = {ln: np.zeros((len(args.seeds), len(items))) for ln in lines}
            pred = {ln: np.zeros((len(args.seeds), len(items)), int) for ln in lines}
            search_ok = {ln: np.zeros((len(args.seeds), len(items))) for ln in ("gr_free4", "gr_fill4", "single4")}
            inside = {ln: np.zeros((len(args.seeds), len(items))) for ln in lines if ln.endswith("4")}
            for si_seed, seed in enumerate(args.seeds):
                M = load_models(args.models, seed, device)
                WM = load_win(args.win_models, seed, d["classes"], device) if args.win_models else None
                fk_set, fk_cnn = M["free"][1]["feat"], M["cnn1d"][1]["feat"]
                step = max(1, int(round(fps / M["free"][1]["cand_fps"])))
                gap = int(round(M["free"][1]["gap_s"] * fps))
                cache = {}
                t0 = time.time()
                for it, (sid, ans, opts, seg) in enumerate(items):
                    S = sessions[sid]
                    if sid not in cache:
                        cache = {sid: {k: features(S["pose"], k) for k in {"raw", fk_set, fk_cnn}}}
                    f = cache[sid]
                    T = len(S["pose"])
                    F = torch.tensor(f[fk_set], device=device)
                    cand_t = torch.arange(0, T, step, device=device)
                    Fc = F[cand_t]
                    a_pos = opts.index(ans)
                    s0, s1, _ = S["segs"][seg]
                    rngs = answer_ranges(S, ans)
                    with torch.no_grad():
                        chosen = {}
                        p = {}
                        p["base_full"], p["base_max"] = full_pred(M["baseline"][0], f["raw"], opts, device)
                        p["cnn1d_full"], p["cnn1d_max"] = full_pred(M["cnn1d"][0], f[fk_cnn], opts, device)
                        chosen["uniform4"] = uniform_idx(0, T)
                        for ln, kind in (("gr_free4", "free"), ("gr_fill4", "fill")):
                            sets, sc = stepwise(M[kind][0], Fc, cand_t, opts, gap, mode=args.score)
                            w = int(sc.argmax())
                            search_ok[ln][si_seed, it] = float(w == a_pos)
                            chosen[ln] = cand_t[sets[w]].tolist()
                        sets, sc = single_top(M["free"][0], Fc, cand_t, opts, gap, mode=args.score)
                        w = int(sc.argmax())
                        search_ok["single4"][si_seed, it] = float(w == a_pos)
                        chosen["single4"] = cand_t[sets[w]].tolist()
                        sets, _ = stepwise(M["free"][0], Fc, cand_t, opts, gap, only=a_pos, mode=args.score)
                        chosen["agr4"] = cand_t[sets[0]].tolist()
                        if scene == "b":
                            chosen["evid4"] = uniform_idx(s0, s1)
                        for ln, fr in chosen.items():
                            p[ln] = judge_pred(M["judge"][0], F, fr, opts)
                            inside[ln][si_seed, it] = sum(any(a <= x < b for a, b in rngs) for x in fr)
                    if WM:
                        p["gr_c4"], _, pick, p["uni_c4"], even = gr_windows(WM, S["pose"], opts, device)
                        for ln, ws in (("gr_c4", pick), ("uni_c4", even)):  # a window counts by its middle frame
                            inside[ln][si_seed, it] = sum(any(a <= q * 15 + 15 < b for a, b in rngs) for q in ws)
                    for ln in lines:
                        pred[ln][si_seed, it] = opts[p[ln]]
                        correct[ln][si_seed, it] = float(p[ln] == a_pos)
                    if (it + 1) % max(1, len(items) // 5) == 0 or it + 1 == len(items):
                        el = time.time() - t0
                        log("PROG", f"scene {scene} seed {seed} {it + 1:>6}/{len(items)}  gr_free4 "
                            f"{correct['gr_free4'][si_seed, :it + 1].mean():.3f}  uniform4 "
                            f"{correct['uniform4'][si_seed, :it + 1].mean():.3f}  eta "
                            f"{fmt_time(el / (it + 1) * (len(items) - it - 1))} | {gpu_status()}")
            # --- summary
            per_item = {ln: correct[ln].mean(0) for ln in lines}
            res = {"n_items": len(items), "lines": {}, "paired": {}, "search_acc": {}, "inside": {}}
            for ln in lines:
                acc_seed = correct[ln].mean(1)
                res["lines"][ln] = {"acc_mean": float(acc_seed.mean()), "acc_sd": float(acc_seed.std()),
                                    "per_seed": acc_seed.tolist()}
                log("PROG", f"scene {scene} {ln:<11} acc {acc_seed.mean():.3f} sd {acc_seed.std():.3f}")
            for ln, v in search_ok.items():
                res["search_acc"][ln] = float(v.mean())
            for ln, v in inside.items():
                res["inside"][ln] = float(v.mean())
            pairs = [(g, "uniform4") for g in MAIN] + [(g, "base_full") for g in MAIN] + \
                    [("gr_free4", "base_max"), ("gr_free4", "cnn1d_full"), ("gr_free4", "cnn1d_max")] + \
                    [("cnn1d_full", "base_full"), ("single4", "gr_free4"), ("gr_fill4", "gr_free4"), ("agr4", "gr_free4")]
            if args.win_models:
                pairs = [("gr_c4", x) for x in ("base_full", "base_max", "cnn1d_full", "cnn1d_max", "gr_free4", "uni_c4")] + pairs
            for a, b in pairs:
                m, se = paired(per_item[a], per_item[b])
                res["paired"][f"{a} - {b}"] = {"mean": m, "sem": se, "verdict": verdict(m, se)}
                log("PROG", f"scene {scene} {a + ' - ' + b:<24} {m:+.3f} +- {se:.3f}  {verdict(m, se)}")
            # per class / per group / confusion
            labels_true = np.array([ans for _, ans, _, _ in items])
            conf = {}
            for ln in lines:
                cm = np.zeros((C, C), int)
                for s in range(len(args.seeds)):
                    for t, pv in zip(labels_true, pred[ln][s]):
                        cm[t, pv] += 1
                conf[ln] = cm
            np.savez(os.path.join(args.out, f"confusion_{scene}.npz"), classes=np.array(d["classes"]),
                     **{ln: conf[ln] for ln in lines})
            groups = defaultdict(list)
            for it, (sid, _, _, _) in enumerate(items):
                groups[sessions[sid]["group"]].append(it)
            res["per_group"] = {g: {ln: float(per_item[ln][ix].mean()) for ln in ("base_full", "cnn1d_max", "uniform4", "gr_free4")}
                                | {"n": len(ix)} for g, ix in groups.items()} if scene == "a" else {}
            res["per_class_recall"] = {ln: [float(conf[ln][c, c] / max(conf[ln][c].sum(), 1)) for c in range(C)]
                                       for ln in lines}
            res["items"] = [{"session": sessions[sid]["vid"], "answer": ans, "options": opts, "seg": seg}
                            for sid, ans, opts, seg in items]
            res["items_skipped"] = int(sessions[0].get("skipped_items", 0)) if sessions else 0
            res["correct_per_item"] = {ln: per_item[ln].tolist() for ln in lines}
            results["scenes"][scene] = res
            save_json(os.path.join(args.out, "results.json"), results)
        write_report(results, os.path.join(args.out, "report.md"))
        log("DONE", f"scenes {','.join(scenes)} in {fmt_time(time.time() - t_all)} -> {short(args.out, 60)}")
        return 0
    except Exception as e:
        log("FAIL", f"{type(e).__name__}: {e}")
        return 1
    finally:
        lock.release()
        log.close()


def write_report(results, path):
    L = ["# GR evaluation", "", f"classes {len(results['classes'])}, seeds {results['args']['seeds']}, "
         f"search score {results['args'].get('score', 'options')}", ""]
    for scene, r in results["scenes"].items():
        L += [f"## scene {scene} ({r['n_items']} items)", "", "| line | accuracy (mean over seeds) | sd | search winner acc | frames in answer clip |",
              "|---|---|---|---|---|"]
        for ln, v in r["lines"].items():
            sa = r["search_acc"].get(ln)
            ins = r["inside"].get(ln)
            L.append(f"| {ln} | {v['acc_mean']:.3f} | {v['acc_sd']:.3f} | {'' if sa is None else f'{sa:.3f}'} | "
                     f"{'' if ins is None or scene == 'a' else f'{ins:.2f}'} |")
        L += ["", "| paired difference (same items) | mean | SEM | verdict (>= 0.03 and > 2 SEM) |", "|---|---|---|---|"]
        for k, v in r["paired"].items():
            L.append(f"| {k} | {v['mean']:+.3f} | {v['sem']:.3f} | {v['verdict']} |")
        L.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
