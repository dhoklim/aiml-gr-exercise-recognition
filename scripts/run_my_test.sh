#!/usr/bin/env bash
# Own filmed test videos -> keypoints -> dataset (all test) -> GR / baseline eval with the shipped final models.
# usage: bash run_my_test.sh <videos ROOT/<class>/<video>> <out dir>
set -euo pipefail
VID="${1:?videos root}"
OUT="${2:?out dir}"
PY="${PY:-python}"   # Python with requirements.txt
REPO="$(cd "$(dirname "$0")/.." && pwd)"
log() { printf '%s %s\n' "$1" "$2" | tee -a "$OUT/run.log"; }

mkdir -p "$OUT"
LOCK="$OUT/.lock"
if [ -e "$LOCK" ]; then echo "[STOP ] another run holds $LOCK"; exit 2; fi
echo $$ > "$LOCK"; trap 'rm -f "$LOCK"' EXIT

N=$(find "$VID" -mindepth 2 -maxdepth 2 -type f \( -iname '*.mp4' -o -iname '*.mov' -o -iname '*.avi' -o -iname '*.mkv' \) | wc -l)
log "[START]" "own test videos $VID -> $OUT ($N videos)"
if [ "$N" -eq 0 ]; then log "[STOP ]" "no videos under $VID/<class>/"; exit 2; fi
find "$VID" -mindepth 2 -maxdepth 2 -type f | sed "s|^$VID/||" | tee -a "$OUT/run.log"

log "[STEP ]" "0/3 upright copies (phone rotation tag applied by ffmpeg; OpenCV here ignores it), 30 fps, no audio"
FF="${FF:-$PY}"      # any Python with imageio-ffmpeg (pip install imageio-ffmpeg)
find "$VID" -mindepth 2 -maxdepth 2 -type f \( -iname '*.mp4' -o -iname '*.mov' -o -iname '*.avi' -o -iname '*.mkv' \) | while IFS= read -r f; do
  rel="${f#$VID/}"; dst="$OUT/norm/${rel%.*}.mp4"; mkdir -p "$(dirname "$dst")"
  [ -s "$dst" ] || "$FF" -I -c "import sys,subprocess,imageio_ffmpeg as m; sys.exit(subprocess.run([m.get_ffmpeg_exe(),'-y','-loglevel','error','-i',sys.argv[1],'-an','-r','30','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',sys.argv[2]]).returncode)" "$f" "$dst" < /dev/null
  log "[PROG ]" "upright $rel"
done
log "[STEP ]" "1/3 keypoints (MediaPipe, complexity 2, CPU)"
"$PY" -u "$REPO/scripts/g1_extract_keypoints.py" --videos "$OUT/norm" --out "$OUT/kp" --max_side 1280 --min_free_gb 1 2>&1 | tee -a "$OUT/run.log"
while IFS= read -r c; do c="${c%$'\r'}"; [ -n "$c" ] && mkdir -p "$OUT/kp/$c"; done < "$REPO/classes.txt"
log "[STEP ]" "2/3 dataset, every video in the test split"
"$PY" -u "$REPO/scripts/g2_build_dataset.py" --keypoints "$OUT/kp" --classes "$REPO/classes.txt" --all_split test --out "$OUT/ds" 2>&1 | tee -a "$OUT/run.log"
log "[STEP ]" "3/3 eval: final GR vs baseline MLP (shipped models, seeds 0 1 2)"
"$PY" -u "$REPO/scripts/g4_gr_eval.py" --data "$OUT/ds/dataset.npz" --models "$REPO/checkpoints/models6" --win_models "$REPO/checkpoints/cnn_gr_final6" --scene a --out "$OUT/eval" 2>&1 | tee -a "$OUT/run.log"
log "[DONE ]" "report: $OUT/eval/report.md"
