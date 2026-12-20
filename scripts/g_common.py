"""Shared helpers for the GR scripts (g1..g4): log lines, guards, GPU status, pose features.

Log convention: English ASCII, one line <= 160 chars, printed and written to a file at once,
keys [START] [GUARD] [STEP ] [PROBE] [SETUP] [PROG ] [WARN ] [SKIP ], last line [DONE ] / [STOP ] / [FAIL ].
"""
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

WIDTH = 160
KEYS = ("START", "GUARD", "STEP", "PROBE", "SETUP", "PROG", "WARN", "SKIP", "DONE", "STOP", "FAIL")

# MediaPipe pose landmark ids used for normalisation
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 11, 12, 23, 24


class Log:
    """Print a keyed line to the screen and append it to a file, unbuffered."""

    def __init__(self, path=None):
        self.f = None
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self.f = open(path, "a", encoding="ascii", errors="replace")

    def __call__(self, key, msg):
        if key not in KEYS:
            raise ValueError(f"unknown log key {key}")
        line = f"[{key:<5}] {msg}".encode("ascii", "replace").decode("ascii")
        line = line.replace("\n", " ")
        if len(line) > WIDTH:
            line = line[: WIDTH - 3] + "..."
        print(line, flush=True)
        if self.f:
            self.f.write(line + "\n")
            self.f.flush()

    def close(self):
        if self.f:
            self.f.close()
            self.f = None


def short(path, n=70):
    """Keep the end of a long path so log lines stay inside the width."""
    s = str(path)
    return s if len(s) <= n else "..." + s[-(n - 3):]


def gpu_status():
    """'gpu0 1234MiB 56%' per GPU, or 'gpu n/a' when nvidia-smi is missing."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout.strip()
        parts = []
        for row in out.splitlines():
            i, mem, util = [x.strip() for x in row.split(",")]
            parts.append(f"gpu{i} {mem}MiB {util}%")
        return " | ".join(parts) if parts else "gpu n/a"
    except Exception:
        return "gpu n/a"


class RunLock:
    """Stop when another copy of the same run holds the lock file (no stale-pid guessing)."""

    def __init__(self, path):
        self.path = path
        self.held = False

    def acquire(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps({"pid": os.getpid(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}))
        self.held = True
        return True

    def release(self):
        if self.held and os.path.exists(self.path):
            os.remove(self.path)
        self.held = False


def free_gb(path):
    p = os.path.abspath(path)
    while not os.path.exists(p):
        p = os.path.dirname(p)
    return shutil.disk_usage(p).free / 1e9


def fmt_time(sec):
    sec = int(max(0, sec))
    return f"{sec // 3600}h{(sec % 3600) // 60:02d}m{sec % 60:02d}s"


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------
# pose sequences
# ----------------------------------------------------------------------------------------------

def fill_missing(pose, detected):
    """Linear interpolation over frames with no person; edges copy the nearest detected frame.
    pose (T,33,3), detected (T,) bool. Returns a new array. Needs at least one detected frame."""
    pose = pose.astype(np.float32).copy()
    idx = np.flatnonzero(detected)
    if len(idx) == 0:
        raise ValueError("no detected frame")
    if len(idx) == len(detected):
        return pose
    t = np.arange(len(detected))
    flat = pose.reshape(len(detected), -1)
    for j in range(flat.shape[1]):
        flat[:, j] = np.interp(t, idx, flat[idx, j])
    return flat.reshape(pose.shape)


def resample(pose, detected, fps_in, fps_out):
    """Nearest-frame resampling to a fixed frame rate."""
    if fps_in <= 0 or abs(fps_in - fps_out) < 1e-3:
        return pose, detected
    n_out = max(1, int(round(len(pose) * fps_out / fps_in)))
    src = np.minimum(np.round(np.arange(n_out) * fps_in / fps_out).astype(int), len(pose) - 1)
    return pose[src], detected[src]


def normalise(pose):
    """Body-size and facing normalisation, frame by frame (T,33,3) -> (T,33,3).
    Per frame: centre = mid-hip, scale = torso length (mid-shoulder to mid-hip), yaw = hip line turned to +x.
    Frame by frame on purpose: a frame's features never depend on other frames, so a long session and a
    short clip are treated alike and no clip boundary leaks into the features."""
    p = pose.astype(np.float32)
    mid_hip = (p[:, L_HIP] + p[:, R_HIP]) / 2
    mid_sh = (p[:, L_SHOULDER] + p[:, R_SHOULDER]) / 2
    p = p - mid_hip[:, None, :]
    torso = np.linalg.norm(mid_sh - mid_hip, axis=1)
    p = p / np.where(torso > 1e-6, torso, 1.0)[:, None, None]
    hip_line = p[:, R_HIP] - p[:, L_HIP]
    ang = np.arctan2(hip_line[:, 2], hip_line[:, 0])  # angle in the x-z (ground) plane
    c, s = np.cos(ang), np.sin(ang)
    z, o = np.zeros_like(c), np.ones_like(c)
    rot = np.stack([np.stack([c, z, s], 1), np.stack([z, o, z], 1), np.stack([-s, z, c], 1)], 1)  # (T,3,3)
    return np.einsum("tij,tkj->tki", rot, p).astype(np.float32)


def features(pose, kind):
    """(T,33,3) -> (T,D). kind: raw (99) | norm (99) | norm_vel (198, velocity = frame difference)."""
    if kind == "raw":
        return pose.reshape(len(pose), -1).astype(np.float32)
    p = normalise(pose)
    f = p.reshape(len(p), -1)
    if kind == "norm":
        return f.astype(np.float32)
    if kind == "norm_vel":
        v = np.diff(f, axis=0, prepend=f[:1])
        return np.concatenate([f, v], 1).astype(np.float32)
    raise ValueError(f"unknown feature kind {kind}")


def feat_dim(kind):
    return {"raw": 99, "norm": 99, "norm_vel": 198}[kind]


def windows(feat, length=30, stride=15):
    """Course p2 windows: (T,D) -> (N,length,D); empty when T < length."""
    starts = range(0, len(feat) - length + 1, stride)
    if len(feat) < length:
        return np.zeros((0, length, feat.shape[1]), np.float32)
    return np.stack([feat[s:s + length] for s in starts]).astype(np.float32)


def load_dataset(path):
    """dataset.npz written by g2: returns dict with per-video arrays split out."""
    z = np.load(path, allow_pickle=False)
    off = z["offsets"]
    allp = z["poses"]
    poses = [allp[off[i]:off[i + 1]].astype(np.float32) for i in range(len(off) - 1)]
    meta = json.loads(str(z["meta_json"]))
    return {
        "poses": poses,
        "labels": z["labels"].astype(int),
        "split": [str(s) for s in z["split"]],
        "group": [str(s) for s in z["group"]],
        "vid": [str(s) for s in z["vid"]],
        "fps": float(z["fps"]),
        "classes": meta["classes"],
        "meta": meta,
    }


def maybe_wandb(enabled, project, name, config, log):
    """Optional W&B run. Returns the run or None. Off unless --wandb is given and a key is set."""
    if not enabled:
        return None
    try:
        import wandb
    except ImportError:
        log("WARN", "wandb is not installed; W&B logging is off")
        return None
    if not os.environ.get("WANDB_API_KEY") and not os.path.exists(os.path.expanduser("~/.netrc")):
        log("WARN", "no W&B key on this machine; W&B logging is off")
        return None
    return wandb.init(project=project, name=name, config=config)
