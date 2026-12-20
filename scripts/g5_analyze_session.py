"""g5: why GR wins or loses in scene b (sessions). Read only: same dataset, models and items as g4, no training.

Per item and seed (count-free search model, the g4 line gr_free4):
  - option scores after each greedy step (1..4 frames), the winner, the judge's answer on the winner's 4 frames
  - which clip of the session each chosen frame comes from
Outputs OUT/g5_rows.json and OUT/g5_report.md with:
  1 judge = search winner rate (scenes a and b)      2 where a wrong winner's frames come from
  3 contest accuracy after 1, 2, 3, 4 frames         4 score margin answer vs best distractor
  5 accuracy by answer clip position and length      6 accuracy by answer class
"""
import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g_common import Log, features, fmt_time, gpu_status, load_dataset, save_json, short  # noqa: E402
from g4_gr_eval import K, build_items, judge_pred, load_models, search_logp, set_logits, stepwise  # noqa: E402


def stepwise_trace(model, Fc, cand_t, opts, gap, mode="options"):
    """Same rule as g4.stepwise for all options, but keeps the score of every option after every step.
    Returns sets (O,K), step_scores (K,O)."""
    dev = Fc.device
    O, Nc = len(opts), len(Fc)
    sel = torch.zeros(O, 0, dtype=torch.long, device=dev)
    ar = torch.arange(Nc, device=dev)
    trace = []
    for k in range(K):
        idx = torch.sort(torch.cat([sel[:, None, :].expand(O, Nc, k), ar[None, :, None].expand(O, Nc, 1)], 2), 2).values
        X = Fc[idx].reshape(O * Nc, k + 1, -1)
        lp = search_logp(set_logits(model, X, torch.full((O * Nc,), k + 1, dtype=torch.long, device=dev)), opts, mode)
        s = lp.reshape(O, Nc, O)[torch.arange(O, device=dev), :, torch.arange(O, device=dev)]
        if k:
            dt = (cand_t[None, :, None] - cand_t[sel][:, None, :]).abs()
            taken = (ar[None, :, None] == sel[:, None, :]).any(2)
            bad = taken | (dt < gap).any(2)
            bad = torch.where(bad.all(1, keepdim=True), taken, bad)
            bad = torch.where(bad.all(1, keepdim=True), torch.zeros_like(bad), bad)
            s = s.masked_fill(bad, float("-inf"))
        best = s.argmax(1)
        trace.append(s[torch.arange(O, device=dev), best])
        sel = torch.sort(torch.cat([sel, best[:, None]], 1), 1).values
    return sel, torch.stack(trace)


def clip_of(t, segs):
    """Index of the segment holding frame t; -1 between segments (real sessions have unlabelled gaps)."""
    for i, (a, b, _) in enumerate(segs):
        if a <= t < b:
            return i
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--eval", required=True, help="g4 output folder (results.json, confusion_a.npz)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--session_clips", type=int, default=5)
    ap.add_argument("--item_seed", type=int, default=0)
    ap.add_argument("--score", choices=["options", "all"], default="all")
    ap.add_argument("--sessions", help="the same sessions.npz as the g4 run (real long videos)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log = Log(os.path.join(args.out, "g5_analyze.log"))
    log("START", f"g5 analyze scene b, score {args.score} -> {short(args.out, 60)}")
    try:
        for f in ("results.json", "confusion_a.npz"):
            if not os.path.exists(os.path.join(args.eval, f)):
                log("STOP", f"g4 output missing: {f}")
                return 2
        g4 = json.load(open(os.path.join(args.eval, "results.json"), encoding="utf-8"))
        if g4["args"].get("score", "options") != args.score:
            log("STOP", f"--score {args.score} differs from the g4 run in --eval ({g4['args'].get('score', 'options')})")
            return 2
        g4_sess = g4["args"].get("sessions")
        if bool(g4_sess) != bool(args.sessions) or (args.sessions and os.path.abspath(g4_sess) != os.path.abspath(args.sessions)):
            log("STOP", f"--sessions differs from the g4 run in --eval ({g4_sess or 'synthetic'})")
            return 2
        d = load_dataset(args.data)
        C, fps = len(d["classes"]), d["fps"]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rows = {"a": [], "b": []}
        items_by = {}
        t0 = time.time()
        for scene in ("a", "b"):
            sessions, items = build_items(d, scene, np.random.default_rng(args.item_seed), args.session_clips,
                                          args.sessions if scene == "b" else None)
            items_by[scene] = (sessions, items)
            same = [{"session": sessions[s]["vid"], "answer": a, "options": o, "seg": g} for s, a, o, g in items]
            if same != g4["scenes"][scene]["items"]:
                log("STOP", f"scene {scene}: items differ from the g4 run (seed or session size changed)")
                return 2
            for si, seed in enumerate(args.seeds):
                M = load_models(args.models, seed, device)
                fk = M["free"][1]["feat"]
                step = max(1, int(round(fps / M["free"][1]["cand_fps"])))
                gap = int(round(M["free"][1]["gap_s"] * fps))
                cache = {}
                for it, (sid, ans, opts, seg) in enumerate(items):
                    S = sessions[sid]
                    if sid not in cache:
                        cache = {sid: torch.tensor(features(S["pose"], fk), device=device)}
                    F = cache[sid]
                    cand_t = torch.arange(0, len(F), step, device=device)
                    Fc = F[cand_t]
                    with torch.no_grad():
                        sets, tr = stepwise_trace(M["free"][0], Fc, cand_t, opts, gap, args.score)
                        ref_sets, ref_sc = stepwise(M["free"][0], Fc, cand_t, opts, gap, mode=args.score)
                        if not (torch.equal(sets, ref_sets) and torch.allclose(tr[-1], ref_sc, atol=1e-5)):
                            log("STOP", f"trace differs from g4 stepwise at scene {scene} item {it} seed {seed}")
                            return 2
                        w = int(tr[-1].argmax())
                        frames = cand_t[sets[w]].tolist()
                        jp = judge_pred(M["judge"][0], F, frames, opts)
                    a_pos = opts.index(ans)
                    rows[scene].append({
                        "seed": seed, "item": it, "answer": ans, "options": opts, "a_pos": a_pos, "winner": w,
                        "judge": jp, "step_scores": tr.T.tolist(), "win_frames": frames,
                        "win_clips": [clip_of(t, S["segs"]) for t in frames], "seg": seg,
                        "clip_labels": [s[2] for s in S["segs"]], "clip_lens": [s[1] - s[0] for s in S["segs"]]})
                    # g4 consistency: judge correctness of gr_free4 must match per seed
                acc = np.mean([r["judge"] == r["a_pos"] for r in rows[scene] if r["seed"] == seed])
                ref = g4["scenes"][scene]["lines"]["gr_free4"]["per_seed"][si]
                if abs(acc - ref) > 1e-9:
                    log("STOP", f"scene {scene} seed {seed}: judge acc {acc:.4f} differs from g4 {ref:.4f}")
                    return 2
                log("PROG", f"scene {scene} seed {seed} done, judge acc {acc:.3f} = g4 | elapsed {fmt_time(time.time() - t0)} | {gpu_status()}")
        save_json(os.path.join(args.out, "g5_rows.json"), {"classes": d["classes"], "rows": rows})
        rep = analyse(rows, d["classes"], np.load(os.path.join(args.eval, "confusion_a.npz")), log)
        with open(os.path.join(args.out, "g5_report.md"), "w", encoding="utf-8") as f:
            f.write(rep)
        log("DONE", f"{len(rows['b'])} scene b rows, {len(rows['a'])} scene a rows -> {short(args.out, 60)}")
        return 0
    except Exception as e:
        log("FAIL", f"{type(e).__name__}: {e}")
        return 1
    finally:
        log.close()


def analyse(rows, classes, conf, log):
    L = ["# g5: scene b analysis (count-free search, gr_free4; search score: see g5_analyze.log)", ""]
    # 1 agreement
    L += ["## 1 judge answer = search winner", ""]
    for s in ("a", "b"):
        r = rows[s]
        agree = np.mean([x["judge"] == x["winner"] for x in r])
        jw = [x for x in r if x["judge"] != x["winner"]]
        L.append(f"- scene {s}: {agree:.3f} of {len(r)} item-seeds; when they differ, judge right {sum(x['judge'] == x['a_pos'] for x in jw)}"
                 f", winner right {sum(x['winner'] == x['a_pos'] for x in jw)} of {len(jw)}")
        log("PROG", f"1 scene {s} judge = winner {agree:.3f} ({len(jw)} differ)")
    rb = rows["b"]
    # 2 wrong winners
    pair = conf["base_full"] * 0
    for k in conf.files:
        if k != "classes":
            pair = pair + conf[k]
    pair = pair + pair.T
    wrong = [x for x in rb if x["winner"] != x["a_pos"]]
    conc, in_ans, confused, src = 0, [], 0, Counter()
    for x in wrong:
        cnt = Counter(c for c in x["win_clips"] if c >= 0)
        in_ans.append(sum(c >= 0 and x["clip_labels"][c] == x["answer"] for c in x["win_clips"]))
        dis = x["options"][x["winner"]]
        if not cnt:  # all 4 frames between labelled segments (real sessions only)
            src[("(no segment)", classes[dis])] += 1
            continue
        clip, n = cnt.most_common(1)[0]
        conc += n >= 3
        lab = x["clip_labels"][clip]
        confused += pair[lab, dis] > 0
        src[(classes[lab], classes[dis])] += 1
    nW = max(len(wrong), 1)
    L += ["", "## 2 where a wrong winner's 4 frames come from", "",
          f"- wrong item-seeds {len(wrong)} of {len(rb)}",
          f"- >= 3 of 4 frames in one clip: {conc / nW:.3f}",
          f"- frames of the wrong winner inside the answer clip: mean {np.mean(in_ans):.2f} of 4",
          f"- (that clip's class, winning distractor) confused in scene a by any line: {confused / nW:.3f}",
          "- most common (clip class -> winning distractor):"]
    L += [f"  - {a} -> {b}: {n}" for (a, b), n in src.most_common(8)]
    log("PROG", f"2 wrong {len(wrong)}: >=3 in one clip {conc / nW:.3f}, confused pair {confused / nW:.3f}")
    # 3 accuracy by number of frames in the contest
    L += ["", "## 3 contest accuracy after 1..4 frames (winner = option with the best score at that step)", ""]
    for k in range(K):
        acc = np.mean([int(np.argmax([s[k] for s in x["step_scores"]])) == x["a_pos"] for x in rb])
        L.append(f"- {k + 1} frame(s): {acc:.3f}")
        log("PROG", f"3 contest with {k + 1} frames: {acc:.3f}")
    # 4 margins
    ok_m, bad_m, ans_s, dis_s = [], [], [], []
    for x in rb:
        fin = [s[-1] for s in x["step_scores"]]
        a = fin[x["a_pos"]]
        best_d = max(v for i, v in enumerate(fin) if i != x["a_pos"])
        (ok_m if a > best_d else bad_m).append(a - best_d)
        ans_s.append(a)
        dis_s.append(best_d)
    L += ["", "## 4 final search score (log p) of the answer vs the best distractor", "",
          f"- median answer score {np.median(ans_s):.3f}, median best-distractor score {np.median(dis_s):.3f}",
          f"- correct items: median margin {np.median(ok_m):+.3f} (n {len(ok_m)}); wrong items: {np.median(bad_m) if bad_m else 0:+.3f} (n {len(bad_m)})",
          f"- best distractor reaches log p > -0.1 (p > 0.90) in {np.mean(np.array(dis_s) > -0.1):.3f} of items",
          f"- options per item with score > log 0.99: mean {np.mean([sum(s[-1] > np.log(0.99) for s in x['step_scores']) for x in rb]):.2f}; answer {np.mean([x['step_scores'][x['a_pos']][-1] > np.log(0.99) for x in rb]):.3f}"]
    # 5 position and length
    L += ["", "## 5 accuracy by answer clip position and length", ""]
    pos = defaultdict(list)
    for x in rb:
        pos[x["seg"]].append(x["winner"] == x["a_pos"])
    L.append("- position: " + ", ".join(f"{p + 1}: {np.mean(v):.3f} (n {len(v)})" for p, v in sorted(pos.items())))
    share = np.array([x["clip_lens"][x["seg"]] / sum(x["clip_lens"]) for x in rb])
    okv = np.array([x["winner"] == x["a_pos"] for x in rb])
    q = np.quantile(share, [1 / 3, 2 / 3])
    for name, m in (("short", share <= q[0]), ("middle", (share > q[0]) & (share <= q[1])), ("long", share > q[1])):
        L.append(f"- answer clip share of the session {name} ({share[m].min():.2f}-{share[m].max():.2f}): {okv[m].mean():.3f} (n {m.sum()})")
    # 6 per class
    L += ["", "## 6 accuracy by answer class (scene b, winner)", ""]
    pc = defaultdict(list)
    for x in rb:
        pc[x["answer"]].append(x["winner"] == x["a_pos"])
    for c, v in sorted(pc.items(), key=lambda kv: np.mean(kv[1])):
        L.append(f"- {classes[c]}: {np.mean(v):.3f} (n {len(v)})")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
