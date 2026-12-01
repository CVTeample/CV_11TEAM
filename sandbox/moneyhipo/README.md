# sandbox/moneyhipo — 모델 1 (초록잎 vs 초록 아님) 학습·평가 코드

검수 전 코드다. 검수 후 `src/`로 옮긴다. 계획은 [docs/프로젝트_구체화.md](../../docs/프로젝트_구체화.md).

## 환경 (데스크톱, NVIDIA GPU)
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install torchinfo numpy matplotlib pillow tqdm
```
2026-12-01 데스크톱에서 torch 2.11.0+cu128, CUDA 사용 확인. GPU가 없으면 CPU로 돈다(사진이 적어 몇 분이면 됨).

## 파일
| 파일 | 하는 일 |
|------|---------|
| `common.py` | 경로·상수, 사진 읽기(폰 사진 회전 정보 반영, 짧은 변 320으로 줄임), 시드 고정 |
| `split.py` | 직접 촬영 사진을 묶음 단위로 학습/검증/평가로 나눠 `splits/model1.csv`에 저장. 웹 사진은 학습에만 |
| `dataset.py` | 데이터셋, 전처리(224, ImageNet 정규화)·증강(none / basic / color) |
| `baseline_hsv.py` | 실험 A: HSV 초록 픽셀 비율 규칙 |
| `models.py` | ResNet18 / VGG19-BN(전이학습), 작은 CNN(처음부터), 학습 범위(feature / finetune / all) |
| `train.py` | 학습 한 번 + 평가 데이터 한 번 측정 + `docs/실험기록.csv`에 한 줄 |
| `evaluate.py` | 지표·혼동행렬 그림·예측 목록·Grad-CAM → `runs/<이름>/eval/` |
| `experiments.py` | 실험 B~F를 차례로 실행 |
| `predict.py` | 학습 결과(`runs/<이름>/`)로 사진 한 장 판정 → 클래스별 확률. 웹앱 도구와 상관없이 씀 |
| `app.py` | 데모 웹앱 초기 버전(Gradio): 사진 업로드 → 판정 + 확률. 지금은 모델 1만 |
| `web_leaves.py` | 위키미디어 커먼즈 '흰 바탕 위 잎' 사진(CC)을 받아 잎 한 장씩 자름 → `data/웹_조각후보/` |
| `web_leaves_review.csv` | 자른 잎을 눈으로 본 검토 결과(초록 비율로 정한 제안 라벨을 고친 것과 뺀 것) |

## 웹 잎 조각 (2026-12-02, 아직 학습에 안 넣음)
- 출처: [Category:Leaves on white background](https://commons.wikimedia.org/wiki/Category:Leaves_on_white_background) 2909장(CC·퍼블릭 도메인, ND 제외) 중 미리보기 1672장만 받음(오래 걸려 중간에 멈춤). 대부분 Dmitry Makeev 표본 스캔(CC BY-SA 4.0)
- 잎 찾기: 바탕색과 다른 부분 → 자(눈금) 줄 지우기 → 덩어리마다 초록 비율. 제안 라벨: 0.85 이상 초록잎, 0.50 이하 초록 아님, 사이는 애매 [시작값]
- 종마다 사진 4장까지 [시작값], 긴 변 256픽셀 이상 잎만 → 조각 191개
- 검토 후: **초록잎 142 / 초록 아님 18 / 애매 4(무늬잎) / 제외 27**(바늘잎·은백양 뒷면 조각·실 모양 잎 등). 출처·라이선스는 `data/웹_조각후보/출처.csv`
- 한 사진에서 나온 조각은 묶음(`wl-<번호>`)이 같다. 웹 사진이라 학습에만 쓴다

## 실행 순서 (저장소 맨 위에서 `cd sandbox\moneyhipo` 후)
```powershell
$env:PYTHONIOENCODING='utf-8'
..\..\.venv\Scripts\python.exe split.py          # 이미 있으면 그대로 둠 (평가 데이터 고정)
..\..\.venv\Scripts\python.exe baseline_hsv.py   # 실험 A
..\..\.venv\Scripts\python.exe experiments.py    # 실험 B~F (RTX 3070에서 약 5분)
..\..\.venv\Scripts\python.exe evaluate.py --name C_resnet18_feature
```

## 데모 웹앱 (초기 버전)
웹앱 도구는 팀에서 아직 안 정해서 일단 Gradio로 만들었다. 다른 도구로 바꾸면 `predict.py`는 그대로 두고 `app.py`만 새로 짠다.
```powershell
..\..\.venv\Scripts\python.exe -m pip install gradio            # 2026-12-02 gradio 6.32.0
..\..\.venv\Scripts\python.exe app.py                           # 브라우저가 http://127.0.0.1:7860 으로 열림
..\..\.venv\Scripts\python.exe app.py --run C_resnet18_finetune # 다른 학습 결과로
..\..\.venv\Scripts\python.exe predict.py 사진.jpg              # 창 없이 판정만
```
- 이 컴퓨터 안에서만 열린다(127.0.0.1, 외부 공유 안 함). Gradio 사용 통계 전송은 끈다
- `runs/C_resnet18_feature/`(학습 결과, git에 안 올림)가 있어야 한다. 없으면 `experiments.py C`를 먼저 돌린다
- 기본 모델 C ResNet18 특징 추출은 [시작값]. 모델 2·이어 붙이기·'애매함' 출력은 아직 없다
- 2026-12-02 확인: 앱이 뜨고 사진을 올리면 판정과 확률이 나옴. 직접 촬영 초록잎 12장 중 11장은 초록잎으로 판정했고, `20261123_135353.jpg`(가장자리가 노랗고 반점 있음, 학습 데이터)는 '초록 아님' 0.68

## 분할 (`splits/model1.csv`, 시드 42)
- 같은 잎을 연달아 찍은 사진은 한 묶음: 촬영 시각 간격 **3초 이하** [시작값]. 사진을 직접 보고 정함(10초로 하면 다른 잎이 7장씩 묶였다)
- 비율 학습:검증:평가 = **6:2:2** [시작값, 구체화 문서 13절 '아직 안 정한 것']
- 결과: 학습 = 직접 초록잎 7 + 웹 초록잎 75 + 직접 초록 아님 38 / 검증 = 초록잎 2 + 초록 아님 12 / 평가 = 초록잎 3 + 초록 아님 13

## 2026-12-01 결과 (모델 1, 전체 표는 `docs/실험기록.csv`)
| 실행 | 데이터 | 검증 정확도 | 평가 정확도 |
|------|--------|-------------|-------------|
| A HSV 규칙(기준 0.80) | 직접 | 0.864 (학습+검증) | 0.812, 초록잎 3장 모두 틀림 |
| C ResNet18 특징 추출 | 직접+웹 | 1.000 | 1.000 |
| C ResNet18 미세조정 | 직접+웹 | 1.000 | 1.000 |
| B 작은 CNN(처음부터) | 직접+웹 | 1.000 | 1.000 |
| D VGG19-BN 특징 추출 | 직접+웹 | 1.000 | 1.000 |
| D VGG19-BN 미세조정 | 직접+웹 | 1.000 | 0.938 |
| E ResNet18 특징 추출 | 직접만 | 0.929 | 1.000 |
| E ResNet18 미세조정 | 직접만 | 1.000 | 1.000 |
| F ResNet18 특징 추출, 증강 없음 | 직접+웹 | 1.000 | 1.000 |
| F ResNet18 특징 추출, 색 증강 | 직접+웹 | 1.000 | 1.000 |

읽는 법과 한계
- **평가 데이터가 16장(초록잎 3장)뿐이라 딥러닝 모델끼리는 차이가 안 난다.** 한 장 틀리면 0.938이다. 모델 비교의 근거로 쓰려면 초록잎 직접 촬영을 더 찍어 검증·평가를 늘려야 한다
- 선택 규칙(구체화 6절: 검증이 같으면 단순한 특징 추출)대로면 **C ResNet18 특징 추출**
- HSV 규칙이 실패한 이유: 가운데를 잘라도 손바닥·낙엽·덤불 같은 배경 색이 섞인다. 초록잎(손 위, 갈색 낙엽 배경)의 초록 비율은 0.09~0.67, 초록 아님(초록 덤불 배경)은 최대 0.70
- **배경 쏠림**: 초록잎은 거의 다 '손 위 + 갈색 낙엽 배경', 초록 아님은 거의 다 '초록 덤불 배경'이다. Grad-CAM으로 보면 ResNet18은 잎을 보고 판정했지만, 작은 CNN은 초록 아님 사진에서 덤불 배경을 보는 경우가 있었다. 배경을 섞어 찍으면(초록잎을 덤불 위에, 단풍을 손 위에) 이 위험이 줄어든다
- 실험 E(웹 사진 '지름길' 확인): 웹 없이 직접 촬영만으로도 평가 1.000이라, 지금 평가 데이터로는 웹 사진 영향이 드러나지 않는다
- 시드 하나(42)로 한 번씩만 돌렸다
