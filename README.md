# LeWorldModel 입력 주파수 비교 실험

**인공지능 텀프로젝트 3 · 김시우 (siwoow)**

현재 상태를 정확하게 읽을 수 있는 잠재표현이 실제 제어에도 유리한지 살펴보는 실험입니다. PushT에서 LeWorldModel의 입력만 원본(`all`), 고주파(`high`), 저주파(`low`)로 바꾸고, 동일한 모델 구조와 학습 설정으로 조건별 세 개의 학습 시드를 비교했습니다.

학습한 인코더를 고정한 뒤 선형 프로브로 위치·각도를 추정하고, 별도로 CEM(Cross-Entropy Method)으로 목표 달성 성공률을 평가합니다. 프로브는 **현재 상태 판독**을 평가하며, 미래 상태 예측 오차를 측정하는 지표는 아닙니다.

기반 구현은 [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm)입니다. 원저자의 모델·학습 코드와 라이선스를 유지하고 주파수 실험 파일을 추가했습니다. [원 논문](https://arxiv.org/abs/2603.19312)을 함께 참고해 주세요.

## 1. 실험 결과

고주파 모델은 세 학습 시드 모두에서 위치·각도 프로브 오차가 가장 작았습니다. 평균 제어 성공률은 원본이 가장 높았습니다. 본 실험에서는 상태를 선형적으로 읽기 쉬워진 것이 더 높은 제어 성공률로 이어지지는 않았습니다.

아래 값은 기존 서버 실행에서 기록한 결과이며, 평균 ± 표본 표준편차는 학습 시드 42·43·44를 기준으로 계산했습니다.

| 입력 | 제어 성공률(%) ↑ | 에이전트 위치 RMSE(px) ↓ | 물체 위치 RMSE(px) ↓ | 물체 각도 MAE(°) ↓ |
|---|---:|---:|---:|---:|
| 원본 (`all`) | **88.00 ± 3.46** | 42.26 ± 0.17 | 13.42 ± 0.63 | 4.62 ± 0.18 |
| 고주파 (`high`) | 84.67 ± 4.62 | **33.77 ± 1.36** | **11.85 ± 0.51** | **3.81 ± 0.09** |
| 저주파 (`low`) | 80.67 ± 5.03 | 41.20 ± 0.92 | 14.02 ± 0.12 | 4.80 ± 0.11 |

| 학습 시드 | 입력 | 성공 수 / 평가 수 | 성공률(%) | 에이전트 위치 RMSE(px) | 물체 위치 RMSE(px) | 물체 각도 MAE(°) |
|---:|---|---:|---:|---:|---:|---:|
| 42 | all | 42 / 50 | 84 | 42.28 | 13.96 | 4.71 |
| 42 | high | 41 / 50 | 82 | 34.42 | 11.26 | 3.71 |
| 42 | low | 38 / 50 | 76 | 41.99 | 14.14 | 4.89 |
| 43 | all | 45 / 50 | 90 | 42.42 | 12.73 | 4.74 |
| 43 | high | 45 / 50 | 90 | 32.22 | 12.17 | 3.82 |
| 43 | low | 43 / 50 | 86 | 40.18 | 13.91 | 4.84 |
| 44 | all | 45 / 50 | 90 | 42.08 | 13.56 | 4.42 |
| 44 | high | 41 / 50 | 82 | 34.69 | 12.12 | 3.90 |
| 44 | low | 40 / 50 | 80 | 41.43 | 14.02 | 4.67 |

## 2. 설치와 저장 경로

실험은 Linux 서버에서 모델당 NVIDIA RTX 2080 Ti 한 장으로 수행했습니다. Python 3.10과 PyTorch 2.8.0+cu128을 사용했습니다. 아래 명령은 NVIDIA GPU가 있는 Linux 환경을 기준으로 합니다.

```bash
git clone https://github.com/siwoow/tp_3_lewm-frequency.git
cd tp_3_lewm-frequency

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128

python -m pip install "stable-worldmodel[train,format]==0.1.1" \
  "stable-pretraining==0.1.8" pygame pymunk shapely imageio imageio-ffmpeg psutil
```

이후 명령은 저장소 최상위 폴더에서 실행합니다. 데이터와 실험 결과는 저장소 바깥의 `data` 폴더에 저장합니다.

```bash
export STABLEWM_HOME="$PWD/../data"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export SDL_VIDEODRIVER=dummy
export MUJOCO_GL=egl
unset PYTHONPATH PYTHONHOME LOCAL_DATASET_DIR
```

GPU 번호는 사용할 장치에 맞게 변경할 수 있습니다. 새 터미널에서는 가상환경과 위 환경변수를 다시 설정해야 합니다.

학습 가중치와 데이터는 저장소에 포함하지 않았습니다. 처음 실행하는 경우 아래 데이터 준비와 학습 과정이 필요합니다. 주요 패키지 버전은 위 설치 명령에 명시했으며, 학습 시점의 전체 패키지 목록은 실행기가 `frequency_logs/<run_id>/requirements-lock.txt`에 자동 기록합니다.

## 3. 데이터 준비

[공식 PushT 데이터](https://huggingface.co/datasets/quentinll/lewm-pusht)의 `pusht_expert_train.h5.zst`를 사용합니다. 압축 파일은 약 13.1GB이며 압축 해제 공간이 추가로 필요합니다. 18,685개 에피소드, 2,336,736개 프레임으로 구성되며 입력 영상은 224×224로 변환합니다.

```bash
python download_data.py --download
```

스크립트가 다운로드와 zstd 압축 해제를 처리합니다. 단일 `.h5.zst` 파일이므로 `tar`로 풀지 않습니다. 준비된 데이터의 위치는 다음과 같습니다.

```text
$STABLEWM_HOME/datasets/pusht_expert_train.h5
```

이미 이 위치에 올바른 HDF5 파일이 있으면 다운로드 스크립트는 파일을 유지합니다. 압축 해제가 중단되어 `.h5.partial` 파일이 남은 경우에는 파일을 확인한 뒤 재시도해야 합니다.

설치와 GPU·데이터·환경 연결을 확인하려면 다음 명령을 사용합니다. 이 명령은 본 학습을 시작하지 않습니다.

```bash
python preflight_frequency.py --with-data --with-env
```

PushT를 사용하므로 `ale-py`가 없어서 ALE 환경을 사용할 수 없다는 경고만으로는 실패한 것이 아닙니다.

## 4. 실험 조건

| 항목 | 설정 |
|---|---|
| 입력 조건 | all / high / low, 조건별 독립 학습 |
| 주파수 분리 | RGB 채널별 공간 2D FFT → 원형 마스크 → 역 FFT |
| 차단 주파수 / gain | 축 Nyquist 주파수의 0.25배 / 1.0 |
| 인코더 / 예측기 | ViT-Tiny / Transformer |
| 잠재 차원 / 관측 이력 | 192 / 3 |
| 학습 시드 | 42, 43, 44 |
| 배치 크기 / 에포크 | 32 / 10 |
| 최적화 | AdamW, 학습률 5e-5, weight decay 0.001 |
| 손실 | 잠재 예측 MSE + 0.1 × SIGReg |
| 데이터 frameskip | 5 |
| 평가 체크포인트 | 각 실행의 10번째 에포크 |

FFT는 잠재벡터가 아니라 **인코더에 입력할 영상**에 적용합니다. `all`은 필터를 적용하지 않고, `low`와 `high`는 서로 보완적인 주파수 마스크를 사용합니다. 필터는 모델의 `encode()` 안에 있으므로 학습과 평가의 현재 관측 및 목표 관측에 같은 조건이 적용됩니다.

아래 재현 명령은 배치 크기 32와 `trainer.precision=32-true`를 명시합니다. 실행기 기본값은 배치 128·BF16이므로 RTX 2080 Ti에서 아래 인자를 생략하지 마세요. `--execute`를 빼면 실제 실행 없이 생성할 명령만 출력합니다.

## 5. 학습

원본 입력·시드 42 모델 하나를 학습하는 명령입니다.

```bash
python run_frequency.py train --mode all --seed 42 \
  --cutoff 0.25 --gain 1 --batch-size 32 --execute \
  trainer.precision=32-true
```

세 조건 × 세 학습 시드 전체를 한 GPU에서 순차 실행하려면 다음 명령을 사용합니다. GPU 학습 시간이 오래 걸리므로 SSH 연결이 끊겨도 유지되는 tmux 세션에서 실행할 수 있습니다.

```bash
for seed in 42 43 44; do
  for mode in all high low; do
    python run_frequency.py train --mode "$mode" --seed "$seed" \
      --cutoff 0.25 --gain 1 --batch-size 32 --execute \
      trainer.precision=32-true || break 2
  done
done
```

단일 모델의 학습·저장 연결만 짧게 확인하려면 학습 명령에 `--smoke`를 추가합니다. 이 경우 별도의 `_smoke` 실행으로 1에포크 중 학습 2배치·검증 1배치만 실행되므로 본 실험 평가에는 사용하지 않습니다.

기존 체크포인트가 있는 동일 실행을 다시 학습하면 덮어쓰지 않고 중단합니다. 새로 학습할 때는 기존 결과와 다른 `STABLEWM_HOME`을 사용하세요.

## 6. CEM 제어 평가

학습을 마친 모델에 대해 평가합니다. `--seed`는 불러올 모델의 학습 시드를, `--eval-seed`는 시작·목표 과제 추출 시드를 지정합니다.

```bash
for seed in 42 43 44; do
  for mode in all high low; do
    python run_frequency.py eval --mode "$mode" --seed "$seed" \
      --cutoff 0.25 --gain 1 --eval-seed 2026 --execute || break 2
  done
done
```

| 항목 | 설정 |
|---|---|
| 과제 수 / 추출 시드 | 50 / 2026 |
| 목표 상태 | 시작 시점으로부터 25환경 스텝 뒤의 데이터 관측 |
| 실행 예산 | 최대 50환경 스텝 |
| CEM 후보 / 반복 / 상위 후보 | 300 / 30 / 30 |
| 분산 배율 | 1.0 |
| horizon / receding_horizon / action_block | 5 / 5 / 5 |
| 후보 평가 | 마지막 예측 잠재벡터와 목표 잠재벡터의 거리 |
| 성공 판정 | 에이전트·물체의 4차원 위치 벡터 거리 < 20px, 물체 각도 오차 < 20° |

성공 판정은 `stable-worldmodel==0.1.1`의 PushT `eval_state()`를 따릅니다. 목표는 데이터에서 가져온 미래 상태이며, 화면의 초록색 영역과 회색 물체의 겹침만으로 성공을 판단하지 않습니다. 성공률은 50개 과제 중 성공한 비율입니다.

## 7. 선형 프로브 평가

각 모델의 인코더를 고정하고, 현재 관측의 잠재벡터에서 에이전트 위치·물체 위치·물체 각도를 읽는 Ridge 회귀 모델을 학습합니다.

```bash
for seed in 42 43 44; do
  for mode in all high low; do
    python probe_frequency.py \
      --checkpoint "frequency/${mode}_c0p25_g1_s${seed}/weights_epoch_10.pt" \
      --train-frames 5000 --test-frames 1000 \
      --split-seed 2026 --batch-size 32 || break 2
  done
done
```

프로브는 에피소드를 90%/10%로 분리한 뒤 학습 5,000프레임과 평가 1,000프레임을 추출합니다. 모든 모델에 동일한 분할과 표본을 사용합니다. 학습 표본 기준으로 잠재벡터를 표준화하고 `Ridge(alpha=1.0)`를 적용합니다. 각도는 사인·코사인으로 추정한 뒤 각도로 변환합니다.

위치는 2차원 거리 기준 RMSE(px), 각도는 주기성을 고려한 MAE(°)로 계산합니다. 이 에피소드 분리는 프로브 라벨의 학습·평가 분리이며, 월드모델 자체의 학습·검증은 원본 구현의 클립 단위 분할을 유지합니다.

## 8. 결과 파일 확인

기본 차단 주파수와 gain에서 실행 ID는 `<mode>_c0p25_g1_s<seed>`입니다. 예를 들어 원본·시드 42는 `all_c0p25_g1_s42`입니다.

| 결과 | 저장 위치 (`$STABLEWM_HOME` 기준) |
|---|---|
| 최종 학습 가중치 | `checkpoints/frequency/<run_id>/weights_epoch_10.pt` |
| 모델 복원 설정 | `checkpoints/frequency/<run_id>/config.json` |
| 학습 전체 설정 | `checkpoints/frequency/<run_id>/config.yaml` |
| 실행 명령·코드 해시 | `frequency_logs/<run_id>/train_command.json`, `eval_command.json` |
| 학습 환경 패키지 목록 | `frequency_logs/<run_id>/requirements-lock.txt` |
| 학습 / 평가 로그 | `frequency_logs/<run_id>/train.log`, `eval.log` |
| CEM 결과 | `frequency/<run_id>/results_eval2026.txt` |
| 평가 영상 | `frequency/<run_id>/env_*.mp4` |
| 프로브 결과 | `frequency_probes/<run_id>/results.json` |
| 프로브 표본 인덱스 | `frequency_probes/<run_id>/probe_rows.npz` |

예를 들어 원본·시드 42의 제어 성공률과 프로브 점수는 다음 파일에서 확인합니다.

```bash
tail -n 20 "$STABLEWM_HOME/frequency_logs/all_c0p25_g1_s42/eval.log"
cat "$STABLEWM_HOME/frequency_probes/all_c0p25_g1_s42/results.json"
```

학습 가중치를 다른 컴퓨터로 옮겨 평가할 때는 `weights_epoch_10.pt`와 같은 폴더의 `config.json`을 함께 복사하고, 위 체크포인트 폴더 구조를 유지합니다. 실행 코드는 이 저장소를 사용해야 `FrequencyJEPA`와 필터 조건을 복원할 수 있습니다.

새 학습과 확률적 CEM 탐색에서는 GPU·패키지 버전 등에 따라 수치가 달라질 수 있습니다. 표는 기록된 실측값이며, 위 명령은 같은 실험 설정을 실행하기 위한 절차입니다.

## 9. 입력 시각화와 추가 파일

같은 장면의 원본·저주파·고주파 입력을 확인할 수 있습니다.

```bash
python inspect_frequency_inputs.py --cutoff 0.25 --frames 4
```

그림은 `frequency_input_checks/cutoff_0.25/input_preview.png`에, 원래 필터 출력은 같은 폴더의 `inputs.npz`에 저장됩니다. 고주파 그림은 보기 쉽게 `clip(0.5 + 10 × high, 0, 1)`로 표시하며, 이 표시용 확대를 학습 입력에 적용하지는 않습니다.

| 파일 | 역할 |
|---|---|
| `frequency_filter.py` | NumPy/PyTorch FFT 필터와 ImageNet 정규화 처리 |
| `frequency_model.py` | 원본 JEPA의 인코딩 단계에 입력 필터 적용 |
| `run_frequency.py` | 조건·시드별 학습 및 CEM 평가 명령 생성·실행·기록 |
| `train_frequency.py` | 학습 시드 설정과 Hydra 설정 경로 지정 |
| `download_data.py` | 공식 데이터 다운로드와 압축 해제 |
| `probe_frequency.py` | 고정된 인코더에 대한 선형 프로브 평가 |
| `inspect_frequency_inputs.py` | 입력 영상과 주파수 분리 결과 시각화 |
| `preflight_frequency.py` / `test_frequency.py` | 설치·데이터 연결 및 필터 동작 확인 |

## 원본 연구 출처

Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun, and Randall Balestriero. **LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels.** arXiv:2603.19312, 2026.

- 원본 저장소: https://github.com/lucas-maes/le-wm
- 원 논문: https://arxiv.org/abs/2603.19312
- 기반 라이브러리: [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel), [stable-pretraining](https://github.com/galilai-group/stable-pretraining)
- 원본 코드의 MIT 라이선스: [LICENSE](LICENSE)
