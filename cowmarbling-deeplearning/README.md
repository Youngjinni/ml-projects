# 소고기 마블링 등급 분류기

이미지에서 소고기 마블링 등급을 분류하는 ResNet50 전이학습 프로젝트입니다. 모델 학습과 카메라를 이용한 실시간 추론을 지원합니다.

- 4인 팀 프로젝트. 모델 검증을 뺀 나머지(데이터 준비, 모델 설계·학습, 카메라 실시간 추론)를 맡았습니다.
- 데이터: [AI Hub](https://www.aihub.or.kr/) 소고기 이미지 약 20,000장 (자세한 내용은 [data/README.md](data/README.md))

## 결과

| 항목 | 내용 |
|---|---|
| 모델 | ResNet50 전이학습 (처음에는 합성곱 층을 직접 쌓은 CNN을 시도했다가 바꿈) |
| 정확도 | 약 70% (팀 발표 당시 검증 결과) |
| 예시 | 아래 그림 세 장은 모두 맞혔고, 예측 점수는 3등급 99.98%, 1++등급 62.5%, 1등급 50.7% |

![예측 결과](results/image.png)

정확도는 팀 발표 때 잰 값입니다. 지금 코드(`src/`)는 2026년 9월에 다시 정리했고, 이 코드로 다시 재지는 않았습니다. 등급별로 몇 개를 맞히고 틀렸는지(혼동행렬)를 남겨 두지 않은 게 아쉽습니다. 다시 학습한다면 이것부터 저장하려고 합니다.

## 폴더 구조

```text
.
├── data/                 # 등급별 이미지 폴더 (예: cow_1, cow_1++, cow_3)
├── models/               # 학습 후 생성되는 모델과 등급 메타데이터 (Git 제외)
├── results/              # 예시 결과 이미지
├── src/
│   ├── train.py          # 모델 학습 실행 파일
│   └── camera.py         # 카메라 실시간 추론 실행 파일
├── requirements.txt
└── .gitignore
```

저장소에는 용량 문제로 등급별 샘플 이미지 1장만 포함되어 있습니다. 전체 데이터셋은 `data/` 아래에 같은 등급별 폴더 구조를 유지해 넣어 주세요.

## 환경 설정

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 모델 학습

```bash
python src/train.py --data-dir data --output models/cow_marbling_resnet.keras
```

주요 옵션:

```bash
python src/train.py --epochs 30 --batch-size 16 --validation-split 0.2
python src/train.py --weights none  # ImageNet 가중치 다운로드 없이 학습
```

학습이 끝나면 모델 파일과 `*.labels.json` 등급 정보 파일이 함께 생성됩니다. 카메라 추론 시 올바른 등급명을 표시하려면 두 파일을 같은 위치에 보관해야 합니다.

## 카메라 실시간 추론

```bash
python src/camera.py --model models/cow_marbling_resnet.keras
```

카메라 창에서 `q` 키를 누르면 종료됩니다. 기본 카메라가 아닌 경우 `--camera-index 1`처럼 카메라 번호를 지정하세요.

## 참고

- 밝은 영역을 찾아 고기 부분을 추정하는 방식입니다. 조명 환경에 따라 `--brightness-threshold`, `--min-area` 값을 조절하세요.
- 학습된 모델은 용량이 클 수 있어 Git에서 제외됩니다.
