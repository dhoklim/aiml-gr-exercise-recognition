"""Selftest for g2..g4 with synthetic keypoints (no video, no MediaPipe), plus unit checks and guard checks.
usage: python -u scripts/g_selftest.py --out <empty test folder>
g1 (MediaPipe) is tested separately in the course env: scripts/g_selftest_g1.py
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from g_common import RunLock, features, fill_missing, normalise  # noqa: E402
from g_models import fill_slots  # noqa: E402

PASS, FAIL = [], []


def check(name, ok, info=""):
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info}", flush=True)


def run(args, expect=0):
    r = subprocess.run([sys.executable, "-u"] + args, capture_output=True, text=True)
    last = [ln for ln in r.stdout.splitlines() if ln.startswith("[")]
    return r.returncode, (last[-1] if last else r.stderr[-300:]), r.stdout


def synth(root, n_cls=6, n_vid=14, rng=None):
    """g1-format files: classes share a base skeleton and differ in how joints move."""
    base = rng.normal(0, 0.3, (33, 3)).astype(np.float32)
    base[[23, 24]] = [[-0.1, 0, 0], [0.1, 0, 0]]
    base[[11, 12]] = [[-0.15, 0.5, 0], [0.15, 0.5, 0]]
    for c in range(n_cls):
        joints = rng.choice(np.arange(13, 33), 6, replace=False)
        freq, amp = 0.5 + 0.4 * c, rng.normal(0, 0.15, (6, 3))
        d = os.path.join(root, f"class_{c}")
        os.makedirs(d, exist_ok=True)
        for v in range(n_vid):
            fps = float(rng.choice([25.0, 30.0, 60.0]))
            T = int(rng.integers(int(3 * fps), int(8 * fps)))
            t = np.arange(T) / fps
            pose = np.repeat(base[None], T, 0) + rng.normal(0, 0.01, (T, 33, 3))
            pose[:, joints] += np.sin(2 * np.pi * freq * t + rng.uniform(0, 6.3))[:, None, None] * amp[None]
            scale, ang = rng.uniform(0.8, 1.2), rng.uniform(-0.6, 0.6)
            rot = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
            pose = (pose * scale) @ rot.T
            det = rng.random(T) > 0.05
            if v == 0 and c == 0:
                det[:] = False
                det[:10] = True  # too few detected frames: g2 must drop it
            pose[~det] = 0
            np.savez_compressed(os.path.join(d, f"vid{v:02d}.npz"), pose=pose.astype(np.float32),
                                vis=np.ones((T, 33), np.float16), detected=det, fps=np.float32(fps),
                                src=f"class_{c}/vid{v:02d}.mp4", label=f"class_{c}", group="")


def unit_checks(rng):
    x = torch.arange(4 * 1 * 1, dtype=torch.float32).reshape(1, 4, 1).repeat(3, 1, 1)
    n = torch.tensor([1, 2, 3])
    got = fill_slots(x, n)[..., 0].tolist()
    check("fill_slots order", got == [[0, 0, 0, 0], [0, 0, 1, 1], [0, 0, 1, 2]], str(got))
    p = rng.normal(0, 0.3, (20, 33, 3)).astype(np.float32)
    ang = 0.7
    rot = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]], np.float32)
    q = (p * 1.7 + np.array([0.3, -0.2, 0.5], np.float32)) @ rot.T
    check("normalise ignores size, yaw, shift", np.allclose(normalise(p), normalise(q), atol=1e-4))
    hl = normalise(p)[:, 24] - normalise(p)[:, 23]
    check("normalise puts hip line on +x", np.allclose(hl[:, 2], 0, atol=1e-5) and (hl[:, 0] > 0).all())
    check("features dims", features(p, "raw").shape == (20, 99) and features(p, "norm_vel").shape == (20, 198))
    det = np.ones(20, bool)
    det[[0, 5, 6, 19]] = False
    pp = p.copy()
    f = fill_missing(pp, det)
    check("fill_missing interpolates", np.allclose(f[5], p[4] + (p[7] - p[4]) / 3, atol=1e-5)
          and np.allclose(f[0], p[1]) and np.allclose(f[19], p[18]))
    sys.path.insert(0, HERE)
    from g3_train import sample_set
    ok = True
    for _ in range(500):
        s = sample_set(300, 4, 6, 3, rng)
        ok &= bool((np.diff(s) >= 15).all() and s.max() < 300 and s.min() >= 0)
    check("sample_set keeps the gap", ok)
    s = sample_set(10, 4, 6, 3, rng)
    check("sample_set short video still gives 4", len(s) == 4 and s.max() < 10)
    from g4_gr_eval import stepwise
    from g_models import SetFree
    torch.manual_seed(0)
    m = SetFree(99, 5).eval()
    Fc = torch.randn(40, 99)
    ct = torch.arange(0, 240, 6)
    with torch.no_grad():
        sets, sc = stepwise(m, Fc, ct, [0, 2, 4], gap=15)
        ok = sets.shape == (3, 4) and torch.isfinite(sc).all()
        ok &= all((torch.diff(ct[sets[o]]) >= 15).all() for o in range(3))
        sets1, sc1 = stepwise(m, Fc, ct, [0, 2, 4], gap=15, only=1)
    check("stepwise sets sorted, gap kept", bool(ok), str(sets.tolist()))
    check("stepwise only=answer equals that row", sets1[0].tolist() == sets[1].tolist() and abs(float(sc1[0] - sc[1])) < 1e-5)
    with torch.no_grad():
        sets, _ = stepwise(m, Fc[:3], ct[:3], [0, 2], gap=15)
    check("stepwise tiny video still returns 4", sets.shape == (2, 4))


def sessions_checks(out, kp, ds, md, g):
    """g2 --all_split, g2s (real long videos) and g4 / g5 --sessions on synthetic sessions."""
    rc, last, _ = run([g("g2_build_dataset.py"), "--keypoints", kp, "--out", os.path.join(out, "ds_alltest"),
                       "--all_split", "test"])
    zt = np.load(os.path.join(out, "ds_alltest", "dataset.npz"))
    check("g2 --all_split test puts every video in test", rc == 0 and set(zt["split"].tolist()) == {"test"}, last)

    classes = json.loads(str(np.load(os.path.join(ds, "dataset.npz"))["meta_json"]))["classes"]
    cls_txt = os.path.join(out, "classes.txt")
    with open(cls_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(classes) + "\n")
    # long videos = 30 fps clips of the given classes joined, with a 20-frame gap of no person between them
    clips = {}
    for c in range(1, 6):
        d = os.path.join(kp, f"class_{c}")
        clips[c] = [os.path.join(d, fn) for fn in sorted(os.listdir(d))
                    if float(np.load(os.path.join(d, fn))["fps"]) == 30.0][:4]
    plan = {"sess_a": [1, 2, 3], "sess_b": [4, 5, 1], "sess_c": [2, 4, 2], "sess_d": [1, 2, 3, 4]}
    kps = os.path.join(out, "kp_sessions", "session")
    os.makedirs(kps)
    rows, used = [], {c: 0 for c in clips}
    for name, cls in plan.items():
        poses, det, t = [], [], 0
        for c in cls:
            z = np.load(clips[c][used[c] % len(clips[c])])
            used[c] += 1
            p, dt = z["pose"], z["detected"].astype(bool)
            rows.append((f"{name}.mp4", t / 30, (t + len(p)) / 30, f"class_{c}"))
            poses += [p, np.zeros((20, 33, 3), np.float32)]
            det += [dt, np.zeros(20, bool)]
            t += len(p) + 20
        np.savez(os.path.join(kps, f"{name}.npz"), pose=np.concatenate(poses), vis=np.ones((t, 33), np.float16),
                 detected=np.concatenate(det), fps=np.float32(30.0), src=f"{name}.mp4", label="session", group="")

    def write_csv(path, rr):
        with open(path, "w", encoding="utf-8") as f:
            f.write("video,start_s,end_s,class\n" + "".join(f"{v},{a:.4f},{b:.4f},{c}\n" for v, a, b, c in rr))
        return path

    seg_ok = write_csv(os.path.join(out, "segments.csv"), rows)
    bad_cls = write_csv(os.path.join(out, "seg_badclass.csv"), rows[:-1] + [(rows[-1][0], rows[-1][1], rows[-1][2], "nope")])
    bad_ovl = write_csv(os.path.join(out, "seg_overlap.csv"), rows + [(rows[0][0], rows[0][1] + 0.5, rows[0][2] + 0.5, rows[0][3])])
    bad_vid = write_csv(os.path.join(out, "seg_novideo.csv"), rows + [("ghost.mp4", 0.0, 1.0, "class_1")])
    sess_out = os.path.join(out, "sessions")
    base = [g("g2s_build_sessions.py"), "--keypoints", os.path.join(out, "kp_sessions"), "--classes", cls_txt]
    for nm, csvp in (("an unknown class", bad_cls), ("overlapping segments", bad_ovl), ("a video with no keypoints", bad_vid)):
        rc, last, _ = run(base + ["--segments", csvp, "--out", os.path.join(out, "sess_bad")])
        check(f"g2s stops on {nm}", rc == 2 and last.startswith("[STOP ]"), last)
    rc, last, so = run(base + ["--segments", seg_ok, "--out", sess_out])
    check("g2s runs", rc == 0 and last.startswith("[DONE ]"), last)
    check("g2s warns about a session with fewer than 3 absent classes", "sess_d" in so and "fewer than 3 absent" in so)
    sys.path.insert(0, HERE)
    from g2s_build_sessions import load_sessions
    cl, S = load_sessions(os.path.join(sess_out, "sessions.npz"))
    first = [s for s in S if s["vid"] == "sess_a"][0]
    n0 = len(np.load(clips[1][0])["pose"])
    check("g2s segments in frames, gaps unlabelled", cl == classes and first["segs"][0] == (0, n0, 1)
          and first["segs"][1][0] == n0 + 20, str(first["segs"]))

    evs = os.path.join(out, "eval_sessions")
    rc, last, so = run([g("g4_gr_eval.py"), "--data", os.path.join(ds, "dataset.npz"), "--models", md, "--out", evs,
                        "--seeds", "0", "--session_clips", "3", "--sessions", os.path.join(sess_out, "sessions.npz")])
    check("g4 --sessions runs", rc == 0 and last.startswith("[DONE ]"), last)
    rb = json.load(open(os.path.join(evs, "results.json"), encoding="utf-8"))["scenes"]["b"]
    by = {s["vid"]: s for s in S}
    ok = rb["n_items"] == 8 and rb["items_skipped"] == 4
    for itm in rb["items"]:
        segs = by[itm["session"]]["segs"]
        present = {x[2] for x in segs}
        ok &= len(itm["options"]) == 4 and itm["answer"] in itm["options"]
        ok &= all(o not in present for o in itm["options"] if o != itm["answer"])
        lens = [b - a if lab == itm["answer"] else -1 for a, b, lab in segs]
        ok &= segs[itm["seg"]][2] == itm["answer"] and lens[itm["seg"]] == max(lens)
    check("g4 real sessions: one item per present class, 3 absent options, longest segment, skips counted", bool(ok),
          f"items {rb['n_items']} skipped {rb['items_skipped']}")
    check("g4 real sessions: evid4 frames all inside the answer class", rb["inside"]["evid4"] == 4.0)
    rc, last, _ = run([g("g4_gr_eval.py"), "--data", os.path.join(out, "ds_group", "dataset.npz"), "--models", md,
                       "--out", os.path.join(out, "eval_badcls"), "--seeds", "0", "--scene", "a"])
    check("g4 stops when the model classes differ from --data", rc == 2 and "classes" in last and last.startswith("[STOP ]"), last)
    rc, last, _ = run([g("g5_analyze_session.py"), "--data", os.path.join(ds, "dataset.npz"), "--models", md,
                       "--eval", evs, "--out", os.path.join(out, "g5_sess"), "--seeds", "0", "--session_clips", "3",
                       "--sessions", os.path.join(sess_out, "sessions.npz")])
    check("g5 --sessions runs and matches g4", rc == 0 and last.startswith("[DONE ]"), last)
    rc, last, _ = run([g("g5_analyze_session.py"), "--data", os.path.join(ds, "dataset.npz"), "--models", md,
                       "--eval", evs, "--out", os.path.join(out, "g5_sess_bad"), "--seeds", "0", "--session_clips", "3"])
    check("g5 stops when --sessions differs from the g4 run", rc == 2 and "--sessions differs" in last, last)

    # final GR (g12) and "one exercise per long video, every class is an option"
    wm, ev1 = os.path.join(out, "win_models"), os.path.join(out, "eval_one")
    rc, last, so = run([g("g12_train_cnn_gr.py"), "--data", os.path.join(ds, "dataset.npz"), "--out", wm, "--seeds", "0", "--epochs", "4"])
    check("g12 trains the search and the judge", rc == 0 and last.startswith("[DONE ]")
          and all(os.path.exists(os.path.join(wm, "seed0", f"win_{k}.pt")) for k in ("free", "judge")), last)
    check("g12 log lines within 160 chars", all(len(ln) <= 160 for ln in so.splitlines()))
    rc, last, _ = run([g("g12_train_cnn_gr.py"), "--data", os.path.join(out, "ds_alltest", "dataset.npz"), "--out", os.path.join(out, "wm_bad")])
    check("g12 stops without a train split", rc == 2 and "no train" in last, last)
    common = [g("g4_gr_eval.py"), "--data", os.path.join(ds, "dataset.npz"), "--models", md, "--seeds", "0", "--scene", "b"]
    rc, last, _ = run(common + ["--all_options", "--sessions", os.path.join(sess_out, "sessions.npz"), "--out", os.path.join(out, "one_bad")])
    check("g4 --all_options refuses a video with several exercises", rc == 1 and "one exercise per video" in last, last)
    rc, last, _ = run(common + ["--all_options", "--out", os.path.join(out, "one_bad2")])
    check("g4 --all_options stops without --sessions", rc == 2 and last.startswith("[STOP ]"), last)
    one = write_csv(os.path.join(out, "segments_one.csv"), [next(r for r in rows if r[0] == f"{n}.mp4") for n in plan])
    rc, last, _ = run(base + ["--segments", one, "--out", os.path.join(out, "sessions_one")])
    check("g2s runs with one segment per video", rc == 0, last)
    rc, last, _ = run(common + ["--all_options", "--sessions", os.path.join(out, "sessions_one", "sessions.npz"), "--win_models", wm, "--out", ev1])
    check("g4 --all_options with the final GR runs", rc == 0 and last.startswith("[DONE ]"), last)
    r1 = json.load(open(os.path.join(ev1, "results.json"), encoding="utf-8"))["scenes"]["b"]
    check("g4 --all_options: one item per video, every class an option", r1["n_items"] == 4
          and all(i["options"] == list(range(len(classes))) for i in r1["items"]), f"items {r1['n_items']}")
    check("g4 has the final GR lines", {"gr_c4", "uni_c4"} <= set(r1["lines"]) and "gr_c4 - cnn1d_max" in r1["paired"]
          and 0 <= r1["inside"]["gr_c4"] <= 4)
    rc, last, _ = run([g("g4_gr_eval.py"), "--data", os.path.join(out, "ds_group", "dataset.npz"), "--models", md, "--seeds", "0",
                       "--scene", "a", "--win_models", wm, "--out", os.path.join(out, "one_bad3")])
    check("g4 stops on other classes with --win_models", rc != 0 and "classes" in last, last)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if os.path.exists(out) and os.listdir(out):
        print(f"[STOP ] test folder is not empty: {out}")
        return 2
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)
    unit_checks(rng)

    kp, ds, md, ev = (os.path.join(out, x) for x in ("kp", "ds", "models", "eval"))
    synth(kp, rng=rng)
    g = lambda s: os.path.join(HERE, s)  # noqa: E731

    rc, last, _ = run([g("g2_build_dataset.py"), "--keypoints", os.path.join(out, "nope"), "--out", ds])
    check("g2 stops on a missing folder", rc == 2 and last.startswith("[STOP ]"), last)
    rc, last, so = run([g("g2_build_dataset.py"), "--keypoints", kp, "--out", ds])
    check("g2 runs", rc == 0 and last.startswith("[DONE ]"), last)
    z = np.load(os.path.join(ds, "dataset.npz"))
    meta = json.loads(str(z["meta_json"]))
    check("g2 dropped the short-detection video", meta["dropped"].get("class_0") == 1, str(meta["dropped"]))
    check("g2 has all three splits", set(z["split"].tolist()) == {"train", "val", "test"})
    check("g2 resampled to 30 fps", float(z["fps"]) == 30.0)

    # split by group: groups must not cross splits
    kpg = os.path.join(out, "kp_group")
    os.makedirs(kpg)
    for c in range(4):
        os.makedirs(os.path.join(kpg, f"c{c}"))
        for v in range(10):
            src = np.load(os.path.join(kp, f"class_{c + 1}", f"vid{v:02d}.npz"))
            dd = {k: src[k] for k in src.files}
            dd["group"] = f"person{v % 5}"
            np.savez(os.path.join(kpg, f"c{c}", f"v{v}.npz"), **dd)
    rc, last, _ = run([g("g2_build_dataset.py"), "--keypoints", kpg, "--out", os.path.join(out, "ds_group")])
    zg = np.load(os.path.join(out, "ds_group", "dataset.npz"))
    gs = {}
    for gg, ss in zip(zg["group"].tolist(), zg["split"].tolist()):
        gs.setdefault(gg, set()).add(ss)
    check("g2 group split keeps each person in one split", rc == 0 and all(len(v) == 1 for v in gs.values()), last)

    lock = RunLock(os.path.join(md, "g3.lock"))
    lock.acquire()
    rc, last, _ = run([g("g3_train.py"), "--data", os.path.join(ds, "dataset.npz"), "--out", md])
    check("g3 stops when another run holds the lock", rc == 2 and last.startswith("[STOP ]"), last)
    lock.release()
    rc, last, so = run([g("g3_train.py"), "--data", os.path.join(ds, "dataset.npz"), "--out", md,
                        "--seeds", "0", "1", "--epochs", "8", "--sets_per_video", "16"])
    check("g3 runs (2 seeds, 8 epochs)", rc == 0 and last.startswith("[DONE ]"), last)
    check("g3 baseline kept the course setting", "s0/baseline: " in so and "batch 16, 30 epochs" in so)
    check("g3 probe chose a batch", "chosen by probe" in so)
    check("g3 log lines within 160 chars", all(len(ln) <= 160 for ln in so.splitlines()))
    files = [os.path.join(md, f"seed{s}", f"{k}.pt") for s in (0, 1) for k in ("baseline", "cnn1d", "free", "fill", "judge")]
    check("g3 wrote 10 model files", all(os.path.exists(f) for f in files))

    rc, last, _ = run([g("g4_gr_eval.py"), "--data", os.path.join(ds, "dataset.npz"), "--models", md,
                       "--out", ev, "--seeds", "0", "1", "2"])
    check("g4 stops on a missing model (seed 2)", rc == 2 and last.startswith("[STOP ]"), last)
    rc, last, so = run([g("g4_gr_eval.py"), "--data", os.path.join(ds, "dataset.npz"), "--models", md,
                        "--out", os.path.join(out, "eval2"), "--seeds", "0", "1", "--session_clips", "3",
                        "--score", "options"])
    check("g4 runs both scenes", rc == 0 and last.startswith("[DONE ]"), last)
    check("g4 log lines within 160 chars", all(len(ln) <= 160 for ln in so.splitlines()))
    r = json.load(open(os.path.join(out, "eval2", "results.json"), encoding="utf-8"))
    ok = set(r["scenes"]) == {"a", "b"}
    if ok:
        a, b = r["scenes"]["a"], r["scenes"]["b"]
        ok &= set(a["lines"]) == {"base_full", "base_max", "cnn1d_full", "cnn1d_max", "uniform4", "gr_free4", "gr_fill4", "single4", "agr4"}
        ok &= "evid4" in b["lines"]
        ok &= all(0 <= v["acc_mean"] <= 1 for v in list(a["lines"].values()) + list(b["lines"].values()))
        print(json.dumps({s: {k: round(v["acc_mean"], 3) for k, v in r["scenes"][s]["lines"].items()} for s in r["scenes"]}))
        ok &= a["lines"]["base_full"]["acc_mean"] > 1.5 / 6 and b["lines"]["evid4"]["acc_mean"] > 0.4
        ok &= b["inside"]["evid4"] == 4.0
    check("g4 results complete and above chance where they must be", bool(ok))
    check("g4 wrote report and confusion", os.path.exists(os.path.join(out, "eval2", "report.md"))
          and os.path.exists(os.path.join(out, "eval2", "confusion_a.npz")))

    # search score over all classes (the default since 2026-12-03): scene a (options = all classes) must not change
    rc, last, so = run([g("g4_gr_eval.py"), "--data", os.path.join(ds, "dataset.npz"), "--models", md,
                        "--out", os.path.join(out, "eval_all"), "--seeds", "0", "1", "--session_clips", "3"])
    check("g4 --score all runs", rc == 0 and last.startswith("[DONE ]"), last)
    ra = json.load(open(os.path.join(out, "eval_all", "results.json"), encoding="utf-8"))
    check("g4 default search score is all", ra["args"].get("score") == "all", str(ra["args"].get("score")))
    same_a = ra["scenes"]["a"]["correct_per_item"] == r["scenes"]["a"]["correct_per_item"]
    check("g4 --score all leaves scene a unchanged (options = all classes there)", same_a)
    for mode, ev_dir in (("options", "eval2"), ("all", "eval_all")):
        rc, last, so = run([g("g5_analyze_session.py"), "--data", os.path.join(ds, "dataset.npz"), "--models", md,
                            "--eval", os.path.join(out, ev_dir), "--out", os.path.join(out, f"g5_{mode}"),
                            "--seeds", "0", "1", "--session_clips", "3", "--score", mode])
        check(f"g5 runs and matches g4 ({mode})", rc == 0 and last.startswith("[DONE ]"), last)
    rc, last, _ = run([g("g5_analyze_session.py"), "--data", os.path.join(ds, "dataset.npz"), "--models", md,
                       "--eval", os.path.join(out, "eval2"), "--out", os.path.join(out, "g5_bad"),
                       "--seeds", "0", "1", "--session_clips", "3", "--score", "all"])
    check("g5 stops when --score differs from the g4 run", rc == 2 and last.startswith("[STOP ]"), last)
    rc, last, _ = run([g("g5_analyze_session.py"), "--data", os.path.join(ds, "dataset.npz"), "--models", md,
                       "--eval", os.path.join(out, "eval2"), "--out", os.path.join(out, "g5_bad2"),
                       "--seeds", "0", "1", "--session_clips", "3", "--item_seed", "1", "--score", "options"])
    check("g5 stops when the items differ from the g4 run", rc == 2 and last.startswith("[STOP ]"), last)

    sessions_checks(out, kp, ds, md, g)

    print(f"[DONE ] selftest pass {len(PASS)} fail {len(FAIL)}" if not FAIL else
          f"[FAIL ] selftest pass {len(PASS)} fail {len(FAIL)}: {', '.join(FAIL)}")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
