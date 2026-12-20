"""g6: demo video with the predicted labels drawn on it.

Run in the course env (python 3.9, mediapipe 0.10.21, opencv, torch):
  python -u scripts/g6_demo.py --video a.mp4 b.mp4 --labels squats - --models MODELS --out OUT
  python -u scripts/g6_demo.py --video long1.mp4 --segments segments.csv --options squats push-ups lunges jacks ...

Per video:
  1 MediaPipe pose with the same settings as g1 (world landmarks, y flipped, model_complexity 2, fresh model),
    plus the image landmarks for drawing the skeleton.
  2 the same preprocessing as g2 (missing frames interpolated, resampled to the models' fps).
  3 predictions of one trained seed:
      - course baseline MLP on every 1-second window (30 frames, stride 15) -> label of the current window,
        and the course rule (probabilities averaged over all windows) -> one label for the video;
      - GR: the search model picks 4 frames per option (whole-class softmax, as g4 by default), the option with
        the best 4-frame score wins, the judge reads those 4 frames -> one label for the video.
  4 drawing: skeleton, the window label (top left), the GR answer (top right), the true label when known,
    a time bar (true segments, window predictions, the 4 GR frames, play head), the 4 GR frames as small
    pictures during the whole video; the frame is outlined when it is one of the 4 GR frames; after the
    video, a still card with the 4 GR frames.
With --win_models (output of g12) GR is the final version: it picks 4 one-second windows per option and a 1D CNN reads
them; the pictures show the middle of each window and the time bar its length.
Colours: green = prediction equals the true label, red = differs, white = true label unknown.

--labels gives one true label per video ("-" = unknown); --segments (CSV video,start_s,end_s,class) gives true
labels by time for long videos. --options limits the GR answer to some classes (default: all classes).
Output: OUT/demo.mp4, OUT/demo_predictions.json, OUT/check/*.png (labelled sample frames to look at).
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g_common import Log, RunLock, features, fill_missing, fmt_time, save_json, short, windows  # noqa: E402

W, H = 1280, 720          # output canvas
BAR_H = 84                # time bar area at the bottom (two strips + colour legend)
END_CARD_S = 3.0
HL_S = 0.2                # a frame within this many seconds of a GR frame is outlined


# ---------------------------------------------------------------------------------------------- pose

def pose_pass(path, complexity=2):
    """Same MediaPipe call as g1.extract. Returns world pose (T,33,3) y flipped, detected (T,), fps,
    image landmarks (T,33,3: x, y in 0..1 of the frame, visibility), frame size (w,h)."""
    import cv2
    import mediapipe as mp
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    poses, det, img = [], [], []
    with mp.solutions.pose.Pose(static_image_mode=False, model_complexity=complexity, smooth_landmarks=True,
                                enable_segmentation=False, min_detection_confidence=0.5,
                                min_tracking_confidence=0.5) as model:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                lm = res.pose_world_landmarks.landmark
                poses.append([[p.x, -p.y, p.z] for p in lm])  # y flipped as in p1 / g1
                det.append(True)
                il = res.pose_landmarks.landmark
                img.append([[p.x, p.y, p.visibility] for p in il])
            else:
                poses.append(np.zeros((33, 3)))
                det.append(False)
                img.append(np.zeros((33, 3)))
    cap.release()
    return (np.asarray(poses, np.float32), np.asarray(det, bool), fps, np.asarray(img, np.float32), size)


def to_model_rate(pose, det, fps_in, fps_out):
    """g2 processing (interp fill + nearest resample). Also returns src (model frame -> video frame)."""
    pose = fill_missing(pose, det)
    if fps_in <= 0 or abs(fps_in - fps_out) < 1e-3:
        return pose, np.arange(len(pose))
    n_out = max(1, int(round(len(pose) * fps_out / fps_in)))
    src = np.minimum(np.round(np.arange(n_out) * fps_in / fps_out).astype(int), len(pose) - 1)
    return pose[src], src


# ---------------------------------------------------------------------------------------------- predictions

def predict(M, pose, opts, fps, score="all", WM=None):
    """pose at model rate (T,33,3). Returns dict with window labels, the course whole-video label and GR."""
    import torch
    from g4_gr_eval import K, judge_pred, set_logits, stepwise
    dev = torch.device("cpu")
    out = {}
    raw = features(pose, "raw")
    w = windows(raw)
    if len(w) == 0:
        w = np.concatenate([raw, np.repeat(raw[-1:], 30 - len(raw), 0)])[None]
    with torch.no_grad():
        pw = torch.softmax(M["baseline"][0](torch.tensor(w)), -1).numpy()  # (N, C) over all classes
    out["win_prob"] = pw
    out["win_label"] = pw.argmax(1)
    po = pw[:, opts].mean(0)
    out["full_label"] = int(opts[int(po.argmax())])
    out["full_prob"] = float(po.max() / po.sum())
    if WM is not None:
        from g12_train_cnn_gr import gr_windows
        a, pa, pick, _, _ = gr_windows(WM, pose, opts, dev)
        out["gr_frames"] = [min(q * 15 + 15, len(pose) - 1) for q in pick]
        out["gr_label"], out["gr_prob"], out["gr_search_winner"] = int(opts[a]), pa, None
        return out
    fk = M["free"][1]["feat"]
    F = torch.tensor(features(pose, fk))
    step = max(1, int(round(fps / M["free"][1]["cand_fps"])))
    gap = int(round(M["free"][1]["gap_s"] * fps))
    cand_t = torch.arange(0, len(F), step)
    with torch.no_grad():
        sets, sc = stepwise(M["free"][0], F[cand_t], cand_t, opts, gap, mode=score)
        win = int(sc.argmax())
        frames = sorted(cand_t[sets[win]].tolist())
        jp = judge_pred(M["judge"][0], F, frames, opts)
        X = F[torch.tensor(frames)][None]
        pj = torch.softmax(set_logits(M["judge"][0], X, torch.tensor([K]))[0, opts], -1)
    out["gr_frames"] = frames
    out["gr_label"] = int(opts[jp])
    out["gr_prob"] = float(pj[jp])
    out["gr_search_winner"] = int(opts[win])
    return out


# ---------------------------------------------------------------------------------------------- truth

def read_segments(path, classes):
    cid = {c: i for i, c in enumerate(classes)}
    seg = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for n, r in enumerate(csv.DictReader(f), start=2):
            if r["class"].strip() not in cid:
                raise ValueError(f"segments line {n}: class '{r['class'].strip()}' is not a model class")
            k = os.path.splitext(os.path.basename(r["video"].strip()))[0].lower()
            seg.setdefault(k, []).append((float(r["start_s"]), float(r["end_s"]), cid[r["class"].strip()]))
    return seg


def truth_at(t_s, label, segs):
    """True class at time t_s (seconds), or -1 when unknown."""
    if segs is not None:
        for a, b, c in segs:
            if a <= t_s < b:
                return c
        return -1
    return label


# ---------------------------------------------------------------------------------------------- drawing

def palette(C):
    import cv2
    hsv = np.zeros((1, C, 3), np.uint8)
    hsv[0, :, 0] = (np.arange(C) * 180 // max(C, 1)).astype(np.uint8)
    hsv[0, :, 1], hsv[0, :, 2] = 200, 230
    return [tuple(int(v) for v in c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0]]


GREEN, RED, WHITE, YELLOW, GREY = (80, 220, 80), (60, 60, 235), (245, 245, 245), (0, 215, 255), (90, 90, 90)


def verdict_colour(pred, true):
    return WHITE if true < 0 else (GREEN if pred == true else RED)


def text_box(img, lines, org, right=False):
    """lines: [(text, colour, scale)]; draws a dark box behind; returns the box (x0,y0,x1,y1)."""
    import cv2
    font = cv2.FONT_HERSHEY_SIMPLEX
    sizes = [cv2.getTextSize(t, font, s, 2)[0] for t, _, s in lines]
    bw = max(w for w, _ in sizes) + 20
    bh = sum(h + 14 for _, h in sizes) + 8
    x0 = org[0] - bw if right else org[0]
    y0 = org[1]
    sub = img[y0:y0 + bh, max(x0, 0):x0 + bw]
    sub[:] = (sub * 0.35).astype(np.uint8)
    y = y0 + 6
    for (t, col, s), (_, h) in zip(lines, sizes):
        y += h + 8
        cv2.putText(img, t, (x0 + 10, y), font, s, col, 2, cv2.LINE_AA)
        y += 6
    return x0, y0, x0 + bw, y0 + bh


def fit(frame):
    """Letterbox a frame into the canvas above the time bar. Returns canvas, scale, offset."""
    import cv2
    h, w = frame.shape[:2]
    s = min(W / w, (H - BAR_H) / h)
    nw, nh = int(w * s), int(h * s)
    canvas = np.zeros((H, W, 3), np.uint8)
    ox, oy = (W - nw) // 2, (H - BAR_H - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas, s, (ox, oy), (nw, nh)


def draw_skeleton(canvas, lm, off, size, conns):
    import cv2
    if lm is None or not lm[:, 2].any():
        return
    ox, oy = off
    nw, nh = size
    pts = [(int(ox + x * nw), int(oy + y * nh)) for x, y, _ in lm]
    for a, b in conns:
        if lm[a, 2] > 0.3 and lm[b, 2] > 0.3:
            cv2.line(canvas, pts[a], pts[b], (255, 200, 80), 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        if lm[i, 2] > 0.3:
            cv2.circle(canvas, p, 3, (255, 255, 255), -1, cv2.LINE_AA)


def draw_bar(canvas, n_frames, fps_v, cur, truth_strip, pred_strip, gr_video_frames, cols, classes, half_s=0.0):
    """Time bar: upper strip = 1 s window predictions, lower strip = true labels (grey = unknown),
    white ticks = the 4 GR frames, yellow line = now; a colour legend of the classes shown underneath."""
    import cv2
    font = cv2.FONT_HERSHEY_SIMPLEX
    x0, x1 = 70, W - 20
    y_pred, y_true = H - BAR_H + 8, H - BAR_H + 28
    L = x1 - x0
    for strip, y, name in ((pred_strip, y_pred, "pred"), (truth_strip, y_true, "true")):
        n = len(strip)
        for i in range(n):
            a, b = x0 + int(i * L / n), x0 + int((i + 1) * L / n)
            c = strip[i]
            cv2.rectangle(canvas, (a, y), (max(a, b - 1), y + 14), cols[c] if c >= 0 else GREY, -1)
        cv2.putText(canvas, name, (14, y + 13), font, 0.5, WHITE, 1, cv2.LINE_AA)
    for f in gr_video_frames:
        x = x0 + int(f * L / max(n_frames, 1))
        cv2.line(canvas, (x, y_pred - 5), (x, y_true + 18), WHITE, 2)
        if half_s:  # length of the window
            h = half_s * fps_v * L / max(n_frames, 1)
            cv2.line(canvas, (int(max(x0, x - h)), y_pred - 5), (int(min(x1, x + h)), y_pred - 5), WHITE, 3)
    xc = x0 + int(cur * L / max(n_frames, 1))
    cv2.line(canvas, (xc, y_pred - 7), (xc, y_true + 20), YELLOW, 3)
    x, y = x0, H - 12
    for c in sorted({c for c in list(pred_strip) + list(truth_strip) if c >= 0}):
        tw = cv2.getTextSize(classes[c], font, 0.45, 1)[0][0]
        if x + tw + 30 > x1:
            break
        cv2.rectangle(canvas, (x, y - 10), (x + 12, y + 2), cols[c], -1)
        cv2.putText(canvas, classes[c], (x + 16, y), font, 0.45, WHITE, 1, cv2.LINE_AA)
        x += tw + 34


TW, TH = 168, 96         # small pictures of the 4 GR frames


def grab(path, frames, img, det, conns):
    """The GR frames drawn on the canvas with their skeleton, read in order like the drawing pass."""
    import cv2
    got, cap, j = {}, cv2.VideoCapture(path), 0
    while j <= max(frames):
        ok, frame = cap.read()
        if not ok:
            break
        if j in frames:
            canvas, _, off, size = fit(frame)
            draw_skeleton(canvas, img[j] if det[j] else None, off, size, conns)
            got[j] = canvas
        j += 1
    cap.release()
    return [got[f] for f in frames]


def small_pictures(stills):
    import cv2
    return [cv2.resize(s[:H - BAR_H], (TW, TH), interpolation=cv2.INTER_AREA) for s in stills]


def draw_pictures(canvas, pics, times, now):
    """Row of the 4 GR frames above the time bar at the right; a yellow frame marks those already passed."""
    import cv2
    x, y = W - 16 - 4 * TW - 3 * 8, H - BAR_H - TH - 14
    for pic, t in zip(pics, times):
        canvas[y:y + TH, x:x + TW] = pic
        cv2.rectangle(canvas, (x - 1, y - 1), (x + TW, y + TH), YELLOW if now >= t else GREY, 2)
        cv2.putText(canvas, f"{t:.1f}s", (x + 6, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, YELLOW, 1, cv2.LINE_AA)
        x += TW + 8


def end_card(stills, title, colour):
    """2 x 2 grid of the 4 GR frames (already drawn canvases) with a caption."""
    import cv2
    card = np.zeros((H, W, 3), np.uint8)
    cw, ch = W // 2 - 30, (H - 90) // 2 - 10
    for k, (img, cap) in enumerate(stills[:4]):
        r, c = divmod(k, 2)
        x, y = 20 + c * (cw + 20), 70 + r * (ch + 10)
        card[y:y + ch, x:x + cw] = cv2.resize(img[:H - BAR_H], (cw, ch), interpolation=cv2.INTER_AREA)
        cv2.putText(card, cap, (x + 8, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, YELLOW, 2, cv2.LINE_AA)
    cv2.putText(card, title, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2, cv2.LINE_AA)
    return card


# ---------------------------------------------------------------------------------------------- main

def open_writer(path, fps):
    import cv2
    for code in ("avc1", "mp4v"):
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*code), fps, (W, H))
        if w.isOpened():
            return w, code
        w.release()
    raise IOError("no mp4 encoder in this OpenCV")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", help="true class per video, '-' = unknown")
    ap.add_argument("--segments", help="CSV video,start_s,end_s,class (true labels by time, long videos)")
    ap.add_argument("--options", nargs="+", help="classes GR may answer (default: all classes)")
    ap.add_argument("--models", required=True, help="output folder of g3")
    ap.add_argument("--win_models", help="output folder of g12: use the final GR (1-second windows read by a 1D CNN)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--score", choices=["options", "all"], default="all")
    ap.add_argument("--complexity", type=int, default=2)
    ap.add_argument("--out_fps", type=float, default=30.0)
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, "check"), exist_ok=True)
    log = Log(os.path.join(args.out, "g6_demo.log"))
    log("START", f"g6 demo {len(args.video)} videos -> {short(args.out, 60)}")
    lock = RunLock(os.path.join(args.out, "g6.lock"))
    if not lock.acquire():
        log("STOP", f"another g6 run holds {short(lock.path)}; delete it only if no run is alive")
        return 2
    writer = None
    try:
        import cv2
        import mediapipe as mp
        import torch
        from g4_gr_eval import load_models
        missing = [v for v in args.video if not os.path.exists(v)]
        if missing:
            log("STOP", f"video not found: {short(missing[0])}")
            return 2
        if args.labels and len(args.labels) != len(args.video):
            log("STOP", f"--labels has {len(args.labels)} entries for {len(args.video)} videos")
            return 2
        for kind in ("baseline", "cnn1d", "free", "fill", "judge"):
            if not os.path.exists(os.path.join(args.models, f"seed{args.seed}", f"{kind}.pt")):
                log("STOP", f"model missing: seed{args.seed}/{kind}.pt")
                return 2
        torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
        M = load_models(args.models, args.seed, torch.device("cpu"))
        classes = list(M["judge"][1]["classes"])
        fps_m = float(M["judge"][1]["fps"])
        WM, unit, half = None, "frame", HL_S
        if args.win_models:
            from g12_train_cnn_gr import load_win
            WM, unit, half = load_win(args.win_models, args.seed, classes, torch.device("cpu")), "window", 0.5
            if abs(fps_m - 30) > 1e-6:
                log("STOP", f"the windows are 1 s at 30 fps, the models have {fps_m} fps")
                return 2
        C = len(classes)
        cid = {c: i for i, c in enumerate(classes)}
        bad = [x for x in (args.options or []) + [l for l in (args.labels or []) if l != "-"] if x not in cid]
        if bad:
            log("STOP", f"not a model class: '{bad[0][:40]}' (classes: {', '.join(classes)[:80]})")
            return 2
        opts = [cid[c] for c in args.options] if args.options else list(range(C))
        segs = read_segments(args.segments, classes) if args.segments else {}
        cols = palette(C)
        conns = list(mp.solutions.pose.POSE_CONNECTIONS)
        log("SETUP", f"classes {C}, GR options {len(opts)}, seed {args.seed}, model fps {fps_m}, score {args.score}, "
            f"MediaPipe complexity {args.complexity}, cpu threads {torch.get_num_threads()}")

        path = os.path.join(args.out, "demo.mp4")
        writer, codec = open_writer(path + ".tmp.mp4", args.out_fps)
        if codec != "avc1":
            log("WARN", f"H.264 encoder not available; wrote {codec} (plays in VLC / most players, not all browsers)")
        report, n_written, t0 = [], 0, time.time()
        for vi, vpath in enumerate(args.video):
            name = os.path.basename(vpath)
            key = os.path.splitext(name)[0].lower()
            label = cid[args.labels[vi]] if args.labels and args.labels[vi] != "-" else -1
            vsegs = segs.get(key) if args.segments else None
            if args.segments and vsegs is None:
                log("WARN", f"{name[:40]}: no row in --segments; true label unknown")
            tv = time.time()
            pose, det, fps_v, img, size = pose_pass(vpath, args.complexity)
            if det.sum() == 0:
                log("SKIP", f"{name[:50]}: no person found in any frame")
                continue
            fps_v = fps_v if fps_v > 0 else fps_m
            pm, src = to_model_rate(pose, det, fps_v, fps_m)
            P = predict(M, pm, opts, fps_m, args.score, WM)
            n = len(pose)
            gr_video = [int(src[f]) for f in P["gr_frames"]]
            # per video frame: current window, true label
            tm = np.minimum(np.round(np.arange(n) * fps_m / fps_v).astype(int), len(pm) - 1)
            nw = len(P["win_label"])
            win_of = np.clip(np.round((tm - 15) / 15).astype(int), 0, nw - 1)
            truth = np.array([truth_at(j / fps_v, label, vsegs) for j in range(n)])
            gr_true = label if vsegs is None else -1
            if vsegs is not None:  # long video: GR is right when its answer is present in the video
                present = {c for _, _, c in vsegs}
                gr_true = P["gr_label"] if P["gr_label"] in present else next((o for o in opts if o in present), -1)
            log("STEP", f"{name[:34]:<34} {n:>5} fr {n / fps_v:5.1f}s det {det.mean():.2f} | course {classes[P['full_label']][:16]}"
                f" | GR {classes[P['gr_label']][:16]} {P['gr_prob']:.2f} | true {classes[label][:16] if label >= 0 else '-'}"
                f" | {time.time() - tv:.0f}s")
            # second pass: draw
            cap = cv2.VideoCapture(vpath)
            big = grab(vpath, gr_video, img, det, conns)
            stills = [(s, f"GR {unit} {k + 1}  t={f / fps_v:.1f}s") for k, (s, f) in enumerate(zip(big, gr_video))]
            pics, pic_t, drawn_hl, j = small_pictures(big), [f / fps_v for f in gr_video], [], 0
            pred_strip = [int(P["win_label"][win_of[min(int(i * n / 200), n - 1)]]) for i in range(200)]
            truth_strip = [int(truth[min(int(i * n / 200), n - 1)]) for i in range(200)]
            def n_out(jj):  # output frames for video frame jj, so the demo keeps real time at --out_fps
                return int(round((jj + 1) * args.out_fps / fps_v)) - int(round(jj * args.out_fps / fps_v))
            while True:
                ok, frame = cap.read()
                if not ok or j >= n:
                    break
                canvas, _, off, fsize = fit(frame)
                draw_skeleton(canvas, img[j] if det[j] else None, off, fsize, conns)
                wl, wp = int(P["win_label"][win_of[j]]), float(P["win_prob"][win_of[j]].max())
                lines = [(f"MLP 1s window: {classes[wl]} {wp:.2f}", verdict_colour(wl, truth[j]), 0.75)]
                if truth[j] >= 0:
                    lines.append((f"true: {classes[truth[j]]}", WHITE, 0.6))
                elif vsegs is not None:
                    lines.append(("true: no exercise here", WHITE, 0.6))
                text_box(canvas, lines, (16, 16))
                text_box(canvas, [(f"GR 4 {unit}s: {classes[P['gr_label']]} {P['gr_prob']:.2f}",
                                   verdict_colour(P["gr_label"], gr_true), 0.75),
                                  (f"course MLP (whole video): {classes[P['full_label']]}",
                                   verdict_colour(P["full_label"], gr_true), 0.6)], (W - 16, 16), right=True)
                draw_pictures(canvas, pics, pic_t, j / fps_v)
                draw_bar(canvas, n, fps_v, j, truth_strip, pred_strip, gr_video, cols, classes, half if WM else 0.0)
                k_hl = [k for k, f in enumerate(gr_video) if abs(j - f) <= half * fps_v]
                if k_hl:
                    cv2.rectangle(canvas, (3, 3), (W - 4, H - BAR_H - 2), YELLOW, 6)
                    cv2.putText(canvas, f"GR {unit} {k_hl[0] + 1}/4", (20, H - BAR_H - 16), cv2.FONT_HERSHEY_SIMPLEX,
                                0.9, YELLOW, 2, cv2.LINE_AA)
                    drawn_hl.append(j)
                for _ in range(n_out(j)):
                    writer.write(canvas)
                    n_written += 1
                if j in (n // 4, n // 2, 3 * n // 4) or j in gr_video:
                    cv2.imwrite(os.path.join(args.out, "check", f"v{vi:02d}_f{j:05d}.png"), canvas)
                j += 1
            cap.release()
            card = end_card(stills, f"{name[:40]}: GR answer {classes[P['gr_label']]} ({P['gr_prob']:.2f})",
                            verdict_colour(P["gr_label"], gr_true))
            cv2.imwrite(os.path.join(args.out, "check", f"v{vi:02d}_endcard.png"), card)
            for _ in range(int(END_CARD_S * args.out_fps)):
                writer.write(card)
                n_written += 1
            exp_hl = sorted({jj for f in gr_video for jj in range(n) if abs(jj - f) <= half * fps_v})
            report.append({
                "video": name, "frames": n, "frames_read_back": j, "fps": fps_v, "detected": float(det.mean()),
                "true": classes[label] if label >= 0 else None,
                "segments": [[a, b, classes[c]] for a, b, c in vsegs] if vsegs else None,
                "options": [classes[o] for o in opts],
                "course_full": classes[P["full_label"]], "course_full_prob": P["full_prob"],
                "gr": classes[P["gr_label"]], "gr_prob": P["gr_prob"], "gr_unit": unit,
                "gr_search_winner": classes[P["gr_search_winner"]] if P["gr_search_winner"] is not None else None,
                "gr_frames_video": gr_video, "gr_times_s": [round(f / fps_v, 2) for f in gr_video],
                "window_labels": [classes[c] for c in P["win_label"]],
                "window_correct": (float(np.mean([P["win_label"][win_of[jj]] == truth[jj] for jj in range(n) if truth[jj] >= 0]))
                                   if (truth >= 0).any() else None),
                "check_highlight_frames_ok": drawn_hl == exp_hl,
                "check_all_frames_drawn": j == n,
            })
            if not report[-1]["check_highlight_frames_ok"] or not report[-1]["check_all_frames_drawn"]:
                log("WARN", f"{name[:40]}: drawing check failed (highlight {drawn_hl == exp_hl}, frames {j}/{n})")
        writer.release()
        writer = None
        if not report:
            log("STOP", "no video could be used")
            return 2
        os.replace(path + ".tmp.mp4", path)
        save_json(os.path.join(args.out, "demo_predictions.json"), {"classes": classes, "seed": args.seed,
                  "codec": codec, "frames_written": n_written, "videos": report})
        log("DONE", f"{len(report)} videos, {n_written} frames ({n_written / args.out_fps:.1f}s) in "
            f"{fmt_time(time.time() - t0)} -> {short(path, 60)}")
        return 0
    except Exception as e:
        log("FAIL", f"{type(e).__name__}: {e}")
        return 1
    finally:
        if writer is not None:
            writer.release()
        lock.release()
        log.close()


if __name__ == "__main__":
    sys.exit(main())
