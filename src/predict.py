"""학습한 모델로 사진 한 장을 판정한다. cascade.py와 웹앱(app/app.py)이 이 파일을 쓴다.

웹앱 도구(Gradio 등)와 상관없이 쓸 수 있게 예측 부분만 따로 뒀다.
도구를 바꾸면 app/app.py만 새로 만들면 된다.

실행(확인용): python -I src/predict.py 사진.jpg --run N_effb0_finetune_direct_ep60
"""

import argparse
import json
from pathlib import Path

import torch

from common import MODEL1_CLASSES, RUNS, device, load_image
from dataset import transform_for
from models import build_model

# 데모에 쓸 모델 1: 실험 N EfficientNet-B0 미세조정, 직접 촬영만, 시드 42 (검증 최고, R8·R11)
DEFAULT_RUN = "N_effb0_finetune_direct_ep60"


class Predictor:
    """runs/<이름>/의 설정과 가중치를 읽어 두고, 사진을 넣으면 클래스별 확률을 돌려준다."""

    def __init__(self, run: str = DEFAULT_RUN, classes=MODEL1_CLASSES):
        self.classes = list(classes)  # 모델 2는 ["단풍", "단풍 아님"]을 넘긴다
        run_dir = RUNS / run
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        self.dev = device()
        self.model = build_model(cfg["model"], pretrained=False, head_dropout=cfg.get("head_dropout", 0.0))
        self.model.load_state_dict(torch.load(run_dir / "best.pth", map_location=self.dev))
        self.model.to(self.dev).eval()
        self.tf = transform_for(cfg, False)  # 그 실행의 평가 때와 같은 전처리
        self.run = run

    def __call__(self, path: str | Path) -> dict:
        """사진 경로 → {클래스 이름: 확률}. 폰 사진 회전 정보도 반영한다."""
        return self.image(load_image(Path(path)))

    @torch.no_grad()
    def image(self, im) -> dict:
        """이미 읽어 줄인 PIL 사진(영상 프레임 등) → {클래스 이름: 확률}."""
        x = self.tf(im).unsqueeze(0).to(self.dev)
        prob = self.model(x).softmax(1)[0].cpu().tolist()
        return {name: p for name, p in zip(self.classes, prob)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    p.add_argument("--run", default=DEFAULT_RUN)
    a = p.parse_args()
    pred = Predictor(a.run)
    for img in a.images:
        probs = pred(img)
        best = max(probs, key=probs.get)
        print(f"{img}: {best} ({probs[best]:.3f})  " + ", ".join(f"{k} {v:.3f}" for k, v in probs.items()))


if __name__ == "__main__":
    main()
