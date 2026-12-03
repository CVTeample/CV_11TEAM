"""학습한 모델 평가: 지표·혼동행렬 그림·틀린 사진 목록·Grad-CAM (구체화 문서 8절).

Grad-CAM: 마지막 합성곱 층의 기울기로 '모델이 사진의 어디를 보고 판정했는지'를 색으로 겹쳐 보여 준다.
잎이 아니라 배경을 보고 있으면 배경으로 답을 외운 것이다.

실행: python evaluate.py --name C_resnet18_finetune
결과: runs/<이름>/eval/ (학습곡선.png, 혼동행렬.png, gradcam.png, 예측.csv, 지표.txt)
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")  # 창 없이 그림 파일만 저장
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import font_manager

from common import DATA, MEAN, MODEL1_CLASSES, RUNS, STD, device, load_image
from dataset import read_split, select, transform_for
from metrics import cm_text, macro_f1, report
from models import build_model, cam_layer

# 그림에 한글이 깨지지 않게 맑은 고딕을 쓴다 (윈도우)
for f in ["Malgun Gothic", "AppleGothic", "NanumGothic"]:
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False


class GradCAM:
    """지정한 층의 출력(특징 지도)과 그 기울기로 Grad-CAM 지도를 만든다."""

    def __init__(self, model, layer):
        self.model = model
        self.feat = None
        self.grad = None
        layer.register_forward_hook(self._save_feat)

    def _save_feat(self, module, inp, out):
        self.feat = out
        # 기울기 없이 예측만 할 때(no_grad)는 걸지 않는다
        if out.requires_grad:
            out.register_hook(self._save_grad)

    def _save_grad(self, g):
        self.grad = g

    def __call__(self, x, target: int) -> np.ndarray:
        self.model.zero_grad()
        out = self.model(x)
        out[0, target].backward()
        # 채널별 기울기 평균을 가중치로 특징 지도를 더한 뒤 ReLU
        w = self.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.feat).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        return (cam / (cam.max() + 1e-8)).detach().cpu().numpy()


def denorm(x: torch.Tensor) -> np.ndarray:
    """정규화된 입력을 다시 0~1 그림으로."""
    img = x.cpu().numpy().transpose(1, 2, 0) * np.array(STD) + np.array(MEAN)
    return np.clip(img, 0, 1)


def plot_history(run_dir, out_dir, name: str) -> None:
    """학습 곡선: epoch마다 학습·검증의 손실과 정확도 (수업 evaluate_history와 같은 그림).

    학습 정확도는 오르는데 검증 정확도가 멈추거나 검증 손실이 다시 오르면 과적합이다.
    """
    path = run_dir / "history.csv"
    if not path.exists():
        return
    import csv

    with open(path, encoding="utf-8-sig") as fp:
        h = list(csv.DictReader(fp))
    if not h:
        return
    ep = [int(r["epoch"]) for r in h]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))
    ax1.plot(ep, [float(r["train_loss"]) for r in h], label="학습")
    ax1.plot(ep, [float(r["val_loss"]) for r in h], label="검증")
    ax1.set_title("손실")
    ax1.set_xlabel("epoch")
    ax1.legend()
    if "train_acc" in h[0]:  # 12-03 전 실행에는 학습 정확도가 없다
        ax2.plot(ep, [float(r["train_acc"]) for r in h], label="학습")
    ax2.plot(ep, [float(r["val_acc"]) for r in h], label="검증")
    if "val_f1" in h[0]:  # 저장 기준(검증 macro F1)
        ax2.plot(ep, [float(r["val_f1"]) for r in h], "--", label="검증 macro F1")
    ax2.set_title("정확도")
    ax2.set_xlabel("epoch")
    ax2.set_ylim(0, 1.02)
    ax2.legend()
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(out_dir / "학습곡선.png", dpi=120)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--split", default="test", choices=["val", "test"])
    a = p.parse_args()

    run_dir = RUNS / a.name
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    dev = device()
    model = build_model(cfg["model"], pretrained=False, head_dropout=cfg.get("head_dropout", 0.0))
    model.load_state_dict(torch.load(run_dir / "best.pth", map_location=dev))
    model.to(dev).eval()
    cam = GradCAM(model, cam_layer(model, cfg["model"]))
    tf = transform_for(cfg, False)  # 학습 때와 같은 평가 전처리 (흑백·전체 축소 설정 반영)

    rows = select(read_split("model1"), a.split, "direct")
    out_dir = run_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_history(run_dir, out_dir, a.name)

    ys, ps, probs, cams, imgs = [], [], [], [], []
    for r in rows:
        x = tf(load_image(DATA / r["path"])).unsqueeze(0).to(dev)
        with torch.no_grad():
            pr = model(x).softmax(1)[0]
        pred = int(pr.argmax())
        ys.append(int(r["label"]))
        ps.append(pred)
        probs.append(float(pr[1]))
        cams.append(cam(x.requires_grad_(True), pred))
        imgs.append(denorm(x[0].detach()))

    rep = report(ys, ps)
    lines = [f"{a.name} / {a.split} {len(rows)}장", f"정확도 {rep['acc']:.3f}, macro F1 {macro_f1(rep):.3f}",
             f"혼동행렬(행=정답, 열=예측) {cm_text(rep['cm'])}"]
    for c, cname in enumerate(MODEL1_CLASSES):
        lines.append(f"{cname}: 정밀도 {rep[c]['precision']:.3f}, 재현율 {rep[c]['recall']:.3f}, F1 {rep[c]['f1']:.3f}, {rep[c]['support']}장")
    (out_dir / "지표.txt").write_text("\n".join(lines), encoding="utf-8")

    with open(out_dir / "예측.csv", "w", encoding="utf-8-sig") as fp:
        fp.write("path,정답,예측,초록 아님 확률,맞음\n")
        for r, y, pd_, pr in zip(rows, ys, ps, probs):
            fp.write(f"{r['path']},{MODEL1_CLASSES[y]},{MODEL1_CLASSES[pd_]},{pr:.3f},{int(y == pd_)}\n")

    # 혼동행렬 그림
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(rep["cm"], cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, rep["cm"][i, j], ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1], MODEL1_CLASSES)
    ax.set_yticks([0, 1], MODEL1_CLASSES)
    ax.set_xlabel("예측")
    ax.set_ylabel("정답")
    ax.set_title(f"{a.name}\n정확도 {rep['acc']:.3f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "혼동행렬.png", dpi=150)
    plt.close(fig)

    # Grad-CAM 그림: 사진마다 원본 위에 지도를 겹침. 제목 = 정답 → 예측 (확률)
    n = len(rows)
    cols = 6
    rows_n = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 2.2, rows_n * 2.4))
    for k, ax in enumerate(np.array(axes).reshape(-1)):
        ax.axis("off")
        if k >= n:
            continue
        ax.imshow(imgs[k])
        ax.imshow(cams[k], cmap="jet", alpha=0.4)
        ok = "O" if ys[k] == ps[k] else "X"
        ax.set_title(f"{ok} {MODEL1_CLASSES[ys[k]]}→{MODEL1_CLASSES[ps[k]]}\n({1 - probs[k]:.2f}/{probs[k]:.2f})",
                     fontsize=8, color="black" if ok == "O" else "red")
    fig.tight_layout()
    fig.savefig(out_dir / "gradcam.png", dpi=110)
    plt.close(fig)
    print("\n".join(lines))
    print(f"저장: {out_dir}")


if __name__ == "__main__":
    main()
