"""Selftest for g6 (demo video). Run in the course env (mediapipe, opencv, torch):
python -u scripts/g_selftest_g6.py --out <empty test folder> --models <g3 output> --videos a.mp4 b.mp4 --labels A B
The two videos should be of two different classes of the models. A long video is made by joining them.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PASS, FAIL = [], []


def check(name, ok, info=""):
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info}", flush=True)


def run(script, args):
    r = subprocess.run([sys.executable, "-u", os.path.join(HERE, script)] + args, capture_output=True, text=True)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("[")]
    return r.returncode, (lines[-1] if lines else r.stderr[-300:]), r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--videos", nargs=2, required=True)
    ap.add_argument("--labels", nargs=2, required=True)
    ap.add_argument("--win_models", required=True, help="output of g12, same classes as --models")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if os.path.exists(out) and os.listdir(out):
        print(f"[STOP ] test folder is not empty: {out}")
        return 2
    os.makedirs(out)
    import cv2
    from g6_demo import H, W, pose_pass
    base = ["--models", a.models]

    rc, last, _ = run("g6_demo.py", ["--video", os.path.join(out, "nope.mp4"), "--out", os.path.join(out, "x1")] + base)
    check("g6 stops on a missing video", rc == 2 and last.startswith("[STOP ]"), last)
    rc, last, _ = run("g6_demo.py", ["--video", a.videos[0], "--labels", "no_such_class", "--out", os.path.join(out, "x2")] + base)
    check("g6 stops on a label that is not a class", rc == 2 and "not a model class" in last, last)
    rc, last, _ = run("g6_demo.py", ["--video"] + a.videos + ["--labels", a.labels[0], "--out", os.path.join(out, "x3")] + base)
    check("g6 stops when --labels and --video differ in count", rc == 2 and last.startswith("[STOP ]"), last)
    os.makedirs(os.path.join(out, "x4"))
    open(os.path.join(out, "x4", "g6.lock"), "w").close()
    rc, last, _ = run("g6_demo.py", ["--video", a.videos[0], "--out", os.path.join(out, "x4")] + base)
    check("g6 stops when the lock exists", rc == 2 and last.startswith("[STOP ]"), last)

    # short clips with true labels
    d1 = os.path.join(out, "clips")
    rc, last, so = run("g6_demo.py", ["--video"] + a.videos + ["--labels"] + a.labels + ["--out", d1] + base)
    check("g6 runs on two clips", rc == 0 and last.startswith("[DONE ]"), last)
    check("g6 log lines within 160 chars", all(len(ln) <= 160 for ln in so.splitlines()))
    r = json.load(open(os.path.join(d1, "demo_predictions.json"), encoding="utf-8"))
    ok = len(r["videos"]) == 2 and all(v["check_highlight_frames_ok"] and v["check_all_frames_drawn"] for v in r["videos"])
    check("g6 drawing checks: every frame drawn, GR frames outlined exactly", bool(ok))
    exp = 0
    for v in r["videos"]:
        exp += int(round(v["frames"] * 30.0 / v["fps"])) + 90
    cap = cv2.VideoCapture(os.path.join(d1, "demo.mp4"))
    n_read = 0
    while True:
        ok_f, fr = cap.read()
        if not ok_f:
            break
        n_read += 1
        shape = fr.shape
    cap.release()
    check("g6 mp4 has the expected frames and size", r["frames_written"] == exp and abs(n_read - exp) <= 1
          and shape[:2] == (H, W), f"written {r['frames_written']} read {n_read} expected {exp}")
    ok = all(len(v["gr_frames_video"]) == 4 and all(0 <= f < v["frames"] for f in v["gr_frames_video"]) for v in r["videos"])
    check("g6 GR gives 4 frames inside each video", bool(ok))
    pngs = os.listdir(os.path.join(d1, "check"))
    check("g6 wrote labelled sample frames and end cards", sum(p.endswith("endcard.png") for p in pngs) == 2 and len(pngs) >= 8)

    # same poses as g1 (the models were trained on g1 output)
    vids = os.path.join(out, "g1_in", "cls")
    os.makedirs(vids)
    import shutil
    shutil.copy(a.videos[0], os.path.join(vids, "clip0.mp4"))
    rc, last, _ = run("g1_extract_keypoints.py", ["--videos", os.path.join(out, "g1_in"), "--out", os.path.join(out, "g1_kp"),
                                                  "--workers", "1"])
    z = np.load(os.path.join(out, "g1_kp", "cls", "clip0.npz"))
    p6, d6, _, _, _ = pose_pass(a.videos[0])
    check("g6 poses equal g1 poses", rc == 0 and p6.shape == z["pose"].shape and np.array_equal(p6, z["pose"])
          and np.array_equal(d6, z["detected"]), last)

    # long video: the two clips joined, with segments
    caps = [cv2.VideoCapture(v) for v in a.videos]
    fps = caps[0].get(cv2.CAP_PROP_FPS) or 30.0
    size = (int(caps[0].get(cv2.CAP_PROP_FRAME_WIDTH)), int(caps[0].get(cv2.CAP_PROP_FRAME_HEIGHT)))
    long_p = os.path.join(out, "long_one.mp4")
    w = cv2.VideoWriter(long_p, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    bounds, t = [], 0
    for c in caps:
        n = 0
        while True:
            ok_f, fr = c.read()
            if not ok_f:
                break
            w.write(cv2.resize(fr, size))
            n += 1
        bounds.append((t / fps, (t + n) / fps))
        t += n
        c.release()
    w.release()
    seg = os.path.join(out, "segments.csv")
    with open(seg, "w", encoding="utf-8") as f:
        f.write("video,start_s,end_s,class\n")
        for (s0, s1), lab in zip(bounds, a.labels):
            f.write(f"long_one.mp4,{s0:.3f},{s1:.3f},{lab}\n")
    from g4_gr_eval import load_models
    import torch
    classes = list(load_models(a.models, 0, torch.device("cpu"))["judge"][1]["classes"])
    other = [c for c in classes if c not in a.labels][:2]
    d2 = os.path.join(out, "long")
    rc, last, _ = run("g6_demo.py", ["--video", long_p, "--segments", seg, "--options"] + a.labels + other + ["--out", d2] + base)
    check("g6 runs on a long video with segments and options", rc == 0 and last.startswith("[DONE ]"), last)
    r2 = json.load(open(os.path.join(d2, "demo_predictions.json"), encoding="utf-8"))["videos"][0]
    ok = r2["segments"] is not None and len(r2["segments"]) == 2 and r2["gr"] in a.labels + other
    ok &= r2["window_correct"] is not None and r2["check_highlight_frames_ok"] and r2["check_all_frames_drawn"]
    check("g6 long video: segments read, GR answers among the options, checks pass", bool(ok),
          f"GR {r2['gr']} window acc {r2['window_correct']}")

    # final GR: 1-second windows
    d3 = os.path.join(out, "long_win")
    args3 = ["--video", long_p, "--segments", seg, "--win_models", a.win_models]
    rc, last, _ = run("g6_demo.py", args3 + ["--out", d3] + base)
    check("g6 runs with the final GR", rc == 0 and last.startswith("[DONE ]"), last)
    r3 = json.load(open(os.path.join(d3, "demo_predictions.json"), encoding="utf-8"))["videos"][0]
    ok = r3["gr_unit"] == "window" and len(r3["gr_frames_video"]) == 4 and r3["check_highlight_frames_ok"] and r3["check_all_frames_drawn"]
    check("g6 final GR: 4 windows, outlined exactly, every frame drawn", bool(ok), f"GR {r3['gr']} at {r3['gr_times_s']}")
    # the same answer as the function g4 uses, on poses read by g6
    from g6_demo import TH, TW, BAR_H, fit, to_model_rate
    from g12_train_cnn_gr import gr_windows, load_win
    p, dt, fv, _, _ = pose_pass(long_p)
    pm, src = to_model_rate(p, dt, fv, 30.0)
    k, _, pick, _, _ = gr_windows(load_win(a.win_models, 0, classes, torch.device("cpu")), pm, list(range(len(classes))), torch.device("cpu"))
    check("g6 shows the answer and the windows of the evaluation code", r3["gr"] == classes[k]
          and r3["gr_frames_video"] == [int(src[q * 15 + 15]) for q in pick])
    # the small pictures really are the chosen moments: compare with the video frames (skeleton lines allowed)
    png = cv2.imread(os.path.join(d3, "check", f"v00_f{r3['frames'] // 2:05d}.png"))
    x0, y0, good = W - 16 - 4 * TW - 3 * 8, H - BAR_H - TH - 14, 0
    for q, f in enumerate(r3["gr_frames_video"]):
        cap, j = cv2.VideoCapture(long_p), 0
        while j <= f:
            _, fr = cap.read()
            j += 1
        cap.release()
        want = cv2.resize(fit(fr)[0][:H - BAR_H], (TW, TH), interpolation=cv2.INTER_AREA)
        got = png[y0:y0 + TH, x0 + q * (TW + 8):x0 + q * (TW + 8) + TW]
        close = (np.abs(want[24:-3, 3:-3].astype(int) - got[24:-3, 3:-3]).max(2) < 12).mean()
        good += close > 0.8
    check("g6 small pictures show the 4 chosen moments", good == 4, f"{good} of 4")
    rc, last, _ = run("g6_demo.py", args3[:4] + ["--win_models", os.path.join(out, "nope"), "--out", os.path.join(out, "x5")] + base)
    check("g6 stops on missing window models", rc != 0 and "model missing" in last, last)

    print(f"[DONE ] g6 selftest pass {len(PASS)} fail {len(FAIL)}" if not FAIL else
          f"[FAIL ] g6 selftest pass {len(PASS)} fail {len(FAIL)}: {', '.join(FAIL)}")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
