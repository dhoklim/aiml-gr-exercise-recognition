# GR scripts (g1 - g15)

The course scripts p1 - p4 are unchanged. The g scripts add the GR experiment on top of them.

| step | script | env | what it does |
|---|---|---|---|
| 1 | `g1_extract_keypoints.py` | course env (python 3.9, mediapipe 0.10.21) | MediaPipe 3D pose for every video in `ROOT/<class>/`, parallel, resumable, stops after `--max_minutes` |
| 2 | `g2_build_dataset.py` | any | keypoint files -> `dataset.npz` (whole sequences, 30 fps, missing frames interpolated, split by person or video; `--all_split test` for own films) |
| 2s | `g2s_build_sessions.py` | any | long videos + a segment CSV -> `sessions.npz` (same processing as g2; frames between segments stay unlabelled) |
| 3 | `g3_train.py` | torch | trains baseline (course ActionMLP, unchanged setting), cnn1d, free, fill, judge for each seed |
| 4 | `g4_gr_eval.py` | torch | GR at run time + comparison lines, scene a (single clip) and b (session; synthetic, or real with `--sessions`) |
| 5 | `g5_analyze_session.py` | torch | scene b analysis (scores after each step, where wrong winners' frames come from) |
| 6 | `g6_demo.py` | course env | demo mp4: skeleton, 1 s window label, GR answer, true label, time bar, the 4 GR frames |
| 7 | `g7_feature_test.py` | torch | preprocessing test: course MLP with raw / norm / norm_vel input, nothing else changed |
| 8 | `g8_window_gr.py` | torch | GR over 1-second windows; every line scored with the softmax over all classes (course p4 rule); `--merge` joins several splits |
| 9a | `g9a_idle_poses.py` | course env | non-exercise poses from 1 fps everyday videos -> `idle.npz` |
| 12 | `g12_train_cnn_gr.py` | torch | **trains the final GR** (search + judge, a 1D CNN reading 1-second windows); g4 and g6 use it with `--win_models` |
| 10, 11 | `g10_cnn_gr.py`, `g11_auto_gr.py` | torch | experiments: the final GR against every other line; letting GR choose the number of windows |
| 13 | `g13_span_gr.py` | torch | experiment: GR must take its 4 windows from one contiguous stretch (length chosen on validation clips) |
| 14 | `g14_agr.py` | torch | diagnostic only, uses the answer: windows searched for the true class, with a wrong-class control |
| 15 | `g15_label_check.py`, `g15r_review_page.py` | torch | wrong-label search: 5-fold suspicion 1 - p(given label), tested on 10% labels changed on purpose; a blind page for the human check of the suspects |
| 9 | `g9_one_exercise.py` | torch | one exercise clip hidden between non-exercise runs: "which exercise?" over all classes |

```
# training data (public videos in ROOT/<class>/) and own short test films (OWN/<class>/), same class list
python -u scripts/g1_extract_keypoints.py --videos data/raw_videos --out data/gr_keypoints
python -u scripts/g1_extract_keypoints.py --videos data/own_videos --out data/own_keypoints
python -u scripts/g2_build_dataset.py --keypoints data/gr_keypoints --classes classes.txt --out data/gr_dataset
python -u scripts/g2_build_dataset.py --keypoints data/own_keypoints --classes classes.txt --all_split test --out data/own_dataset
python -u scripts/g3_train.py --data data/gr_dataset/dataset.npz --out checkpoints/gr
python -u scripts/g12_train_cnn_gr.py --data data/gr_dataset/dataset.npz --out checkpoints/gr_cnn
# own long videos in LONG/session/, segments.csv = video,start_s,end_s,class
python -u scripts/g1_extract_keypoints.py --videos data/long_videos --out data/long_keypoints
python -u scripts/g2s_build_sessions.py --keypoints data/long_keypoints --segments segments.csv --classes classes.txt --out data/sessions
python -u scripts/g4_gr_eval.py --data data/own_dataset/dataset.npz --models checkpoints/gr --sessions data/sessions/sessions.npz --all_options --win_models checkpoints/gr_cnn --out data/output/gr_eval
python -u scripts/g6_demo.py --video a.mp4 b.mp4 --labels squats push-ups --models checkpoints/gr --win_models checkpoints/gr_cnn --out data/output/demo
python -u scripts/g6_demo.py --video long1.mp4 --segments segments.csv --models checkpoints/gr --win_models checkpoints/gr_cnn --out data/output/demo_long
```

Search score (`--score`, g4, g5, g6): `all` (default since 2026-12-03) = log softmax over every class, then the option
columns; `options` = softmax over the options only (the earlier rule; it saturates in scene b). Scene a is the same
under both, because there the options are all classes.

`--all_options` (g4): long videos with one exercise each, "which exercise is in this video?" over every class. Without it:

Real sessions (scene b with `--sessions`): one item per class present in a long video; options = that class + 3 classes
absent from the video, so a video must leave out at least 3 classes (with 6 classes: at most 3 exercises per video).
A class filmed in two segments of one video counts once; "frames in the answer clip" counts both segments.

Tests: `python -u scripts/g_selftest.py --out <empty folder>` (synthetic keypoints, g2 - g5, g2s),
`python -u scripts/g_selftest_g1.py --out <empty folder> --videos <a few mp4>` (course env, MediaPipe) and
`python -u scripts/g_selftest_g6.py --out <empty folder> --models <g3 output> --win_models <g12 output> --videos a.mp4 b.mp4 --labels A B` (course env).

Whole-video lines of g4 (`base_full`, `base_max`, `cnn1d_full`, `cnn1d_max`): softmax over all classes since 2026-12-16,
the same rule as the GR search; before that it was over the options only and put these lines far too low in scene b.
