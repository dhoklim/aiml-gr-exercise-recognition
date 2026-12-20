"""g15r: a page for the human check of g15's suspects. Blind: suspects and as many unsuspected clips, shuffled, no label shown.

The person names the exercise in each clip and sends the copied answers back; --answers scores them against the key.
make  : g15r --results lab/results.json --videos ROOT --out PAGE.html --key KEY.json       (needs imageio_ffmpeg)
score : g15r --key KEY.json --answers answers.txt        one line per clip: "<number> <exercise number, 0 = cannot tell>"
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

KO = {"push-up": "푸시업", "squat": "스쿼트", "lateral raise": "사이드 레터럴 레이즈", "leg raises": "레그 레이즈",
      "hip thrust": "힙 쓰러스트", "russian twist": "러시안 트위스트"}

PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>영상 운동 확인</title><style>body{font-family:system-ui,sans-serif;max-width:720px;margin:0 auto;padding:16px;line-height:1.5}
section{border-top:1px solid #bbb;padding:16px 0}video{width:100%;max-height:60vh;background:#000}label{display:inline-block;margin:6px 14px 0 0}
textarea{width:100%;height:120px}button{padding:10px 16px;font-size:16px}</style>
<h1>영상 운동 확인</h1><p>영상마다 어떤 운동인지 고르세요. 두 운동이 섞였거나 여섯 가지에 없으면 "판단 불가"입니다.
모델의 답과 원래 라벨은 일부러 적지 않았습니다.</p>@BODY@
<section><button onclick="go()">답 모으기</button><p>아래 글을 복사해 채팅에 붙여 주세요.</p><textarea id="t" readonly></textarea></section>
<script>function go(){let o=[];for(let i=1;i<=@N@;i++){let e=document.querySelector('input[name=q'+i+']:checked');o.push(i+' '+(e?e.value:'-'))}
let t=document.getElementById('t');t.value=o.join('\\n');t.select()}</script></html>"""


def clip64(path, ff):
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "c.mp4")
        subprocess.run([ff, "-v", "error", "-y", "-i", path, "-an", "-t", "20", "-vf", "scale=360:-2,fps=20", "-c:v", "libx264", "-crf", "30",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", p], check=True)
        return base64.b64encode(open(p, "rb").read()).decode()


def main():
    ap = argparse.ArgumentParser()
    for a in ("--results", "--videos", "--out", "--answers"):
        ap.add_argument(a)
    ap.add_argument("--key", required=True)
    ap.add_argument("--top", type=int, default=10, help="the most suspicious clips to show")
    args = ap.parse_args()
    if args.answers:
        key = json.load(open(args.key, encoding="utf-8"))
        ans = dict(line.split()[:2] for line in open(args.answers, encoding="utf-8") if line.strip())
        tab = {True: [0, 0, 0, 0], False: [0, 0, 0, 0]}  # same as label, same as GR only, another answer, cannot tell / empty
        for i, c in enumerate(key["items"], 1):
            a = ans.get(str(i), "-")
            h = key["classes"][int(a) - 1] if a.isdigit() and int(a) else None
            k = 3 if h is None else 0 if h == c["label"] else 1 if h == c["gr_answer"] else 2
            tab[c["suspect"]][k] += 1
            print(f"{i:>3} {c['vid']:<34} label {c['label']:<14} gr {c['gr_answer']:<14} person {h or 'cannot tell'}")
        for s in (True, False):
            print(f"{'suspects' if s else 'others':<9} label right {tab[s][0]}  label wrong, GR right {tab[s][1]}  label wrong, GR wrong {tab[s][2]}  open {tab[s][3]}")
        return 0
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    clean = json.load(open(args.results, encoding="utf-8"))["clean"]
    classes = list(KO)
    sus, rest = clean[:args.top], [c for c in clean[args.top:] if not c["gr_disagrees"]]  # clean is sorted by suspicion
    rng = np.random.default_rng(0)
    items = [{**c, "suspect": True} for c in sus] + [{**rest[i], "suspect": False} for i in rng.choice(len(rest), len(sus), replace=False)]
    items = [items[i] for i in rng.permutation(len(items))]
    html = []
    for i, c in enumerate(items, 1):
        cls, name = c["vid"].split("/")
        path = next(p for p in (os.path.join(args.videos, cls, n + e) for n in (name, f"{cls}_{name.rsplit('_', 1)[1]}") for e in (".mp4", ".MOV", ".mov", ".avi")) if os.path.exists(p))
        opt = "".join(f'<label><input type="radio" name="q{i}" value="{v}"> {t}</label>' for v, t in list(enumerate(KO.values(), 1)) + [(0, "판단 불가")])
        html.append(f'<section><h2>{i}번</h2><video controls muted loop playsinline preload="metadata" src="data:video/mp4;base64,{clip64(path, ff)}"></video><div>{opt}</div></section>')
    open(args.out, "w", encoding="utf-8").write(PAGE.replace("@N@", str(len(items))).replace("@BODY@", "".join(html)))
    json.dump({"classes": classes, "items": items}, open(args.key, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{len(sus)} suspects + {len(items) - len(sus)} others -> {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
