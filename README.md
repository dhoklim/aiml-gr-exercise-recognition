# 운동 영상 분류: Guided Frame Retention (GR)

인공지능과머신러닝 Final Project (개인). MediaPipe 3D 키포인트로 운동 6종을 영상 단위로 분류한다.
최종 모델은 **GR**이다. 영상을 1초 창으로 자르고, 운동마다 근거가 되는 1초 창 4개를 골라 겨루게 한 뒤, 이긴 운동의 창 4개를 1D CNN이 읽어 답한다.
제공된 베이스라인 MLP(수업 p3·p4)와 비교했다.

클래스: `push-up`, `squat`, `lateral raise`, `leg raises`, `hip thrust`, `russian twist` (`classes.txt`)

## 1. 설치

Python 3.9 (확인한 환경: 3.9.25, Windows, CPU)

```
pip install -r requirements.txt
```

GPU가 있으면 자동으로 쓰고, 없으면 CPU로 돈다.

## 2. 재실행 순서

모든 명령은 이 폴더(README.md가 있는 곳)에서 실행한다. 키포인트를 레포에 넣어 두었으므로 2단계부터 바로 할 수 있다.

```
# (1) 키포인트 추출: 영상이 있을 때만. 영상은 레포에 없다 (ROOT/<클래스>/<영상> 구조)
python -u scripts/g1_extract_keypoints.py --videos <영상 폴더> --out data/keypoints

# (2) 데이터셋: 30 fps로 맞추고, 사람이 안 잡힌 프레임은 보간, 영상 단위로 학습 70 / 검증 15 / 테스트 15
python -u scripts/g2_build_dataset.py --keypoints data/keypoints --classes classes.txt --out data/dataset

# (3) 학습: 베이스라인 MLP와 1D CNN 등 (시드 3개)
python -u scripts/g3_train.py --data data/dataset/dataset.npz --out checkpoints/models6_new

# (4) 학습: 최종 GR (탐색 모델 + 판별 모델, 시드 3개)
python -u scripts/g12_train_cnn_gr.py --data data/dataset/dataset.npz --out checkpoints/cnn_gr_final6_new

# (5) 평가: 테스트 26개, 베이스라인과 비교, 혼동 행렬
python -u scripts/g4_gr_eval.py --data data/dataset/dataset.npz --models checkpoints/models6_new --win_models checkpoints/cnn_gr_final6_new --scene a --out results/test_new
```

제출한 모델로 평가만 하려면 (5)에서 `--models checkpoints/models6 --win_models checkpoints/cnn_gr_final6`을 쓴다.
결과는 `results/test_new/report.md`(정확도 표)와 `confusion_a.npz`(혼동 행렬)에 저장된다.

## 3. 데모 실행

영상 파일과 정답(모르면 `-`)을 주면 예측을 그린 MP4를 만든다.

```
python -u scripts/g6_demo.py --video a.mp4 b.mp4 --labels squat push-up --models checkpoints/models6 --win_models checkpoints/cnn_gr_final6 --out results/demo
```

화면 왼쪽 위는 1초 창의 예측, 오른쪽 위는 GR의 영상 단위 답과 확신도(맞으면 초록, 틀리면 빨강), 아래 막대는 창마다의 예측과 정답, 작은 그림 4개는 GR이 고른 근거 창이다.

## 4. 결과 요약

| 방법 | Kaggle 테스트 26개 | UCF101 외부 16개 (푸시업·스쿼트) | 직접 촬영 3개 (예비) | 운동 하나 + 운동 아닌 장면 4개 (예비, 130문항) |
|---|---|---|---|---|
| 베이스라인 MLP (창 평균, 수업 p4) | 0.949 | 0.813 | 0.556 | 0.449 |
| 베이스라인 MLP (가장 높은 창) | 0.949 | 0.771 | 0.333 | 0.741 |
| **최종 GR** | **0.923** | **0.833** | **0.667** | **0.682** |

- 짧은 영상에서는 GR과 베이스라인의 차이가 보이지 않는다 (테스트 26개: −0.026 ± 0.018).
- 운동 아닌 장면이 섞이면 GR이 베이스라인의 창 평균보다 높다 (+0.233 ± 0.055). 베이스라인의 가장 높은 창과는 차이가 보이지 않는다.
- 가장 자주 헷갈린 쌍은 스쿼트 → 레그 레이즈 (`results/figures/confusion_matrix.png`).
- 직접 촬영 3개(푸시업·스쿼트·레터럴 레이즈, 정면): GR은 레터럴 레이즈를 스쿼트로 틀렸다 (`results/own_videos3`, 결과 전 예상은 `PREDICTION.txt`). 영상은 올리지 않았다. 다시 돌리는 방법은 `scripts/run_my_test.sh` (경로는 각자 환경에 맞게 수정).
- 테스트 26개·외부 16개·직접 촬영 3개는 최종 모델의 시드 3개 평균, (다) 칸은 분할 5번 × 시드 3. ± 는 표준오차. 자세한 실험과 분석은 보고서 PDF에 있다.

## 5. 폴더

| 경로 | 내용 |
|---|---|
| `scripts/g1` ~ `g15` | 이 프로젝트의 코드. 단계별 설명은 `scripts/README_scripts.md` |
| `scripts/p1` ~ `p4` | 수업에서 받은 베이스라인 코드 (그대로, `num_classes`만 6) |
| `data/keypoints/<클래스>/*.npz` | 영상 174개의 MediaPipe 키포인트: `pose (T, 33, 3)`, `vis`, `detected`, `fps`, `label` |
| `checkpoints/models6` | 베이스라인 MLP, 1D CNN 등 (`seed0` ~ `seed2`) |
| `checkpoints/cnn_gr_final6` | 최종 GR의 탐색 모델 `win_free.pt`, 판별 모델 `win_judge.pt` |
| `results/` | 테스트 26개, UCF101 외부 16개, 직접 촬영 3개의 평가 결과, 혼동 행렬 |

원본 영상과 데모 영상은 올리지 않았다.

## 6. 데이터 출처

- Kaggle *Workout/Exercises Video* (22종 652개)에서 6종 174개를 썼다. Hugging Face 복사본 `34data/workout-vids`에서 받았다. 원본 라이선스는 CC BY-NC-SA 4.0이다. 이 레포의 키포인트는 그 영상에서 추출한 것이며 같은 조건(비상업, 출처 표시, 동일 조건)을 따른다.
- UCF101 (Soomro et al., 2012): 외부 시험과 방법 비교에만 썼다. 키포인트는 올리지 않았다.
