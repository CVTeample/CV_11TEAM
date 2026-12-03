"""학습한 모델로 사진 한 장을 판정한다. 웹앱(app.py)이 이 파일을 쓴다.

웹앱 도구(Gradio 등)와 상관없이 쓸 수 있게 예측 부분만 따로 뒀다.
도구를 바꾸면 app.py만 새로 만들면 된다.

실행(확인용): python predict.py 사진.jpg --run C_resnet18_feature
"""

import argparse
import json
from pathlib import Path

import torch

from common import MODEL1_CLASSES, RUNS, device, load_image
from dataset import transform_for
from models import build_model

# [시작값] 데모에 쓸 기본 모델: 실험기록에서 고른 C ResNet18 특징 추출 (구체화 6절 선택 규칙)
DEFAULT_RUN = "C_resnet18_feature"


class Predictor:
    """runs/<이름>/의 설정과 가중치를 읽어 두고, 사진을 넣으면 클래스별 확률을 돌려준다."""

    def __init__(self, run: str = DEFAULT_RUN):
        run_dir = RUNS / run
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        self.dev = device()
        self.model = build_model(cfg["model"], pretrained=False, head_dropout=cfg.get("head_dropout", 0.0))
        self.model.load_state_dict(torch.load(run_dir / "best.pth", map_location=self.dev))
        self.model.to(self.dev).eval()
        self.tf = transform_for(cfg, False)  # 그 실행의 평가 때와 같은 전처리
        self.run = run

    @torch.no_grad()
    def __call__(self, path: str | Path) -> dict:
        """사진 경로 → {클래스 이름: 확률}. 폰 사진 회전 정보도 반영한다."""
        x = self.tf(load_image(Path(path))).unsqueeze(0).to(self.dev)
        prob = self.model(x).softmax(1)[0].cpu().tolist()
        return {name: p for name, p in zip(MODEL1_CLASSES, prob)}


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
