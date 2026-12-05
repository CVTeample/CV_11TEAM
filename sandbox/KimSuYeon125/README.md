# 김수연 개인 작업

Gradio 사진 데모와 개인 실험 실행 코드, 촬영 검토 자료를 관리한다. 모델·전처리·학습·예측은 [팀 공통 코드](../moneyhipo/README.md)를 직접 사용한다.

## 날짜별 작업과 결과

### 2026-12-02 · 첫 예비 실험과 Gradio 데모

직접 촬영한 100장 중 경계 사진 8장을 보류했다. 나머지는 학습 55장, 검증 14장, 평가 23장으로 나눴다. 같은 평가 사진에서 ResNet18은 **87.0%(20/23)**, 작은 CNN은 **95.7%(22/23)**였다. 비교 기준인 HSV는 기본 기준에서 87.0%, 학습·검증 사진으로 조정한 기준에서 95.7%였다. 사진을 올리면 초록잎 판정과 확률을 볼 수 있는 개인 Gradio 화면을 만들었다. [예비 평가와 오분류 설명](new_photo_results/모델1_예비평가.txt)

### 2026-12-03 · R4 코드 정리와 모델 1 개인 비교

개인 폴더의 공통 코드 복사본을 정리했다. Gradio 화면과 개인 실험 실행 코드를 이 폴더에 두고, 모델·전처리·학습·예측은 팀 폴더에서 직접 불러온다. **직접 촬영한 개인 사진만** 사용해 두 모델을 비교했다. 학습 사진은 1차 촬영분 82장 또는 1·2차 촬영분 130장이고, 검증 35장과 평가 28장은 네 번 모두 같다. ImageNet 특징 추출, 시드 42, 최대 60에포크, patience 10을 사용하고 검증 macro F1로 최적 가중치를 골랐다.

| 모델 | 학습 사진 | 최고 검증 macro F1 | 평가 정확도 |
|---|---:|---:|---:|
| ResNet18 | 82장 | 0.844 | 92.9% (26/28) |
| ResNet18 | 130장 | 1.000 | 100% (28/28) |
| MobileNetV3-Small | 82장 | 0.971 | 100% (28/28) |
| MobileNetV3-Small | 130장 | 0.971 | 100% (28/28) |

개인 평가에서 `1000038536.jpg` 한 장을 실험 준비 단계에 보류했다. 팀 분할 v2는 유지했다. 두 조건은 촬영 차수와 시드 1개의 영향을 받으므로 개인 예비 결과로 기록한다. Gradio에는 130장으로 학습한 두 가중치를 연결하고, 실제 사진에서 모델별 판정과 확률 표시를 확인했다.

[상세 실험기록](new_photo_results/실험기록.csv) · [개인 작업기록](작업기록.txt) · [조율 요청 R9](../../docs/조율_요청.md#r9-개인-모델-1-실험-결과-검토-12-03-수연)

### 2026-12-04 · 모델 2 개인 예비 실험

새 단풍색 기준으로 분류한 개인 사진 107장 중 예외 9장을 제외했다. 단풍 66장, 단풍 아님 32장을 잎 묶음 단위로 나눴다. 세 모델 모두 학습 58장, 검증 20장, 평가 20장으로 동일하다. 평가에는 단풍 14장과 단풍 아님 6장이 있다.

ImageNet 특징 추출, 시드 42, 최대 60에포크, patience 10으로 학습했다. 검증 macro F1이 가장 높았던 가중치를 저장했고, 동률일 때는 검증 손실이 낮은 쪽을 골랐다. 개인 `train_KSY_model2.py`는 torchvision을 직접 사용한다.

| 모델 | 최고 검증 macro F1 | 평가 정확도 | 평가 macro F1 | 실제 에포크 |
| --- | ---: | ---: | ---: | ---: |
| ResNet18 | 0.890 | 70% (14/20) | 0.670 | 15 |
| EfficientNet-B0 | 1.000 | 55% (11/20) | 0.549 | 27 |
| MobileNetV3-Small | 0.947 | 60% (12/20) | 0.596 | 18 |

이 결과는 시드 하나와 평가 사진 20장으로 얻었다. EfficientNet-B0는 검증 macro F1이 가장 높았고, 같은 평가에서는 ResNet18이 가장 많이 맞혔다. 2단계 데모 기본값은 검증 기준에 따른 EfficientNet-B0이며 화면에서 다른 모델로 바꿀 수 있다.

2단계 데모는 저장소 루트에서 `& $py sandbox/KimSuYeon125/app2.py`로 실행한다. 기본 주소는 http://127.0.0.1:7862 이다. 1차가 초록 아님을 예측할 때만 2차가 실행된다. 기존 `app.py`는 별도로 사용할 수 있다.

## 실행 환경

저장소 루트에서 PowerShell로 실행한다. 기존 개인 가상환경이 있으면 설치 단계는 생략한다.

```powershell
$py = ".\sandbox\KimSuYeon125\.venv\Scripts\python.exe"
# 가상환경이 없을 때만 아래 설치 명령을 실행한다.
python -m venv sandbox/KimSuYeon125/.venv
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install gradio numpy pillow tqdm
```

## Gradio 사진 데모

```powershell
& $py sandbox/KimSuYeon125/app.py
```

기본 주소는 http://127.0.0.1:7861 이다. 1·2차 촬영분으로 학습한 가중치가 있으면 MobileNetV3-Small과 ResNet18을 화면에서 선택할 수 있다. 이전 개인 모델은 `app.py --run resnet18_new_photos`로 실행한다. 가중치와 설정 파일은 해당 실행 폴더에 있어야 하며, 가중치는 Git에 포함되지 않는다.

## 개인 실험 실행 방법

팀 분할 v2에서 개인 촬영분만 사용한다. 두 조건의 검증·평가 사진은 같고, 학습에 1차 촬영분만 사용할지 1·2차를 모두 사용할지만 바꾼다. R7에서 예외로 제안한 사진 한 장은 개인 실험에서 보류한다. 이전 23장 평가와는 분할이 다르므로 새 두 조건을 서로 비교한다.

```powershell
# 분할 파일만 준비한다. 모델을 학습하거나 평가하지 않는다.
& $py sandbox/KimSuYeon125/run_new_photos.py prepare --batch first
& $py sandbox/KimSuYeon125/run_new_photos.py prepare --batch both
```

실험을 시작할 때만 아래 명령을 실행한다. 기본 모델은 MobileNetV3-Small 특징 추출이며, `--model resnet18` 또는 `--model efficientnet_b0`로 바꿀 수 있다. 첫 학습에는 사전학습 가중치 다운로드가 필요할 수 있다.

```powershell
& $py sandbox/KimSuYeon125/run_new_photos.py train --batch first
& $py sandbox/KimSuYeon125/run_new_photos.py train --batch both
```

분할과 결과는 `personal_experiments/first/`와 `personal_experiments/both/`에 각각 저장한다. 기존 사진 검토표는 `label_review/`, 기존 평가 결과는 `new_photo_results/`에 있다.
