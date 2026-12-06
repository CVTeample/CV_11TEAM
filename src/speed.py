"""모델별 추론 속도 재기 (실험 D·M의 '성능과 추론 속도'). 데모는 GPU 없는 노트북이라 CPU 기준으로 잰다.

- 사진 한 장(224×224)을 넣고 판정까지 걸리는 시간. 앞의 5번은 데우기로 빼고 30번 평균
- 학습 결과(가중치)와 상관없이 구조만 같으면 속도는 같아서, 가중치 없이 모델 구조만 만든다
- 결과: runs/추론속도.csv (모델, 파라미터 수, CPU ms/장, GPU ms/장)
- 학습이 돌고 있을 때 재면 느리게 나오니, 다른 학습이 없을 때 돌린다

실행: python speed.py
"""

import time

import torch

from common import RUNS
from models import build_model

MODELS = ["smallcnn", "mobilenet_v3_small", "efficientnet_b0", "resnet18", "vgg19_bn"]
WARMUP, REPEAT = 5, 30


@torch.no_grad()
def measure(model, dev: torch.device) -> float:
    """사진 1장 판정 평균 시간(ms)."""
    model.to(dev).eval()
    x = torch.randn(1, 3, 224, 224, device=dev)
    for _ in range(WARMUP):
        model(x)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(REPEAT):
        model(x)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / REPEAT * 1000


def main() -> None:
    torch.set_num_threads(4)  # [시작값] 노트북 정도의 CPU 코어 수로 맞춤
    lines = ["모델,파라미터 수(백만),CPU ms/장,GPU ms/장"]
    for name in MODELS:
        m = build_model(name, pretrained=False)
        n = sum(p.numel() for p in m.parameters()) / 1e6
        cpu = measure(m, torch.device("cpu"))
        gpu = measure(m, torch.device("cuda")) if torch.cuda.is_available() else float("nan")
        lines.append(f"{name},{n:.2f},{cpu:.1f},{gpu:.1f}")
        print(f"{name:20s} 파라미터 {n:6.2f}M  CPU {cpu:7.1f} ms  GPU {gpu:6.1f} ms")
    (RUNS / "추론속도.csv").write_text("\n".join(lines), encoding="utf-8-sig")
    print(f"저장: {RUNS / '추론속도.csv'}")


if __name__ == "__main__":
    main()
