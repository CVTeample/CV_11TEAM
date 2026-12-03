"""[임시] 실험 G 추가 평가: 학습 데이터를 줄였을 때 빠진 직접 촬영 사진으로 다시 평가한다.

실험 G는 학습 데이터(직접 촬영 + 웹)를 같은 잎 묶음 단위로 25/50/75%만 남겨 학습했다.
남지 않은 직접 촬영 사진은 그 모델이 한 번도 안 본 사진이라 평가에 쓸 수 있다.
train.subsample은 같은 시드면 묶음 순서가 같아서 25% ⊂ 50% ⊂ 75%가 된다.
그래서 75% 모델이 안 본 사진은 세 모델 모두 안 본 사진이고, 이걸 '공통 추가 평가'로 쓴다.
웹 사진은 촬영 조건이 달라 평가에서 뺀다. 100%는 남는 사진이 없어 평가 55장만 있다.

재학습은 하지 않고 runs/G_frac*_s*/best.pth를 그대로 읽는다.
결과: runs/G_추가평가.csv, 화면 출력

실행: python g_unused_test.py
"""

import csv
import json

import torch
from torch.utils.data import DataLoader

from common import RUNS, device
from dataset import LeafDataset, read_split, select, transform_for
from models import build_model
from train import predict, subsample

FRACS = [0.25, 0.5, 0.75, 1.0]
SEEDS = [42, 7, 123]


def acc_on(model, rows, cfg, dev) -> tuple:
    """rows로 평가해 (맞힌 수, 전체 수, 틀린 파일 목록)을 돌려준다."""
    if not rows:
        return 0, 0, []
    dl = DataLoader(LeafDataset(rows, transform_for(cfg, False)), batch_size=64, num_workers=0)
    ys, ps, _, _ = predict(model, dl, dev)
    wrong = [r["path"].split("/")[-1] for r, y, p in zip(rows, ys, ps) if y != p]
    return sum(y == p for y, p in zip(ys, ps)), len(rows), wrong


def main() -> None:
    dev = device()
    rows = read_split("model1")
    test = select(rows, "test", "direct")
    train_all = select(rows, "train", "direct_web")  # 실험 G 학습 때와 같은 후보
    out = [["시드", "비율", "학습 장수", "평가55 정확도", "자기 미사용 장수", "자기 미사용 정확도",
            "공통 추가 장수", "공통 추가 정확도", "평가55+공통 정확도", "공통 추가에서 틀린 사진"]]
    for seed in SEEDS:
        # 75% 모델이 안 본 직접 촬영 사진 = 이 시드의 공통 추가 평가
        kept75 = {r["path"] for r in subsample(train_all, 0.75, seed)}
        common = [r for r in train_all if r["source"] == "직접촬영" and r["path"] not in kept75]
        n0 = sum(r["label"] == "0" for r in common)
        print(f"\n시드 {seed}: 공통 추가 평가 {len(common)}장 (초록잎 {n0}, 초록 아님 {len(common) - n0})")
        for frac in FRACS:
            name = f"G_frac{int(frac * 100)}_s{seed}"
            cfg = json.loads((RUNS / name / "config.json").read_text(encoding="utf-8"))
            model = build_model(cfg["model"], pretrained=False, head_dropout=cfg.get("head_dropout", 0.0))
            model.load_state_dict(torch.load(RUNS / name / "best.pth", map_location=dev))
            model.to(dev)
            kept = {r["path"] for r in subsample(train_all, frac, seed)}
            # 25·50·75%가 서로 포함 관계인지 확인 (아니면 공통 추가 평가에 본 사진이 섞임)
            assert frac > 0.75 or kept <= kept75, "묶음이 겹치지 않음: 공통 추가 평가가 성립 안 함"
            own = [r for r in train_all if r["source"] == "직접촬영" and r["path"] not in kept]
            tc, tn, _ = acc_on(model, test, cfg, dev)
            oc, on, _ = acc_on(model, own, cfg, dev)
            pool = common if frac <= 0.75 else []
            cc, cn, cw = acc_on(model, pool, cfg, dev)
            f = lambda c, n: f"{c / n:.3f}" if n else "-"
            out.append([seed, f"{int(frac * 100)}%", len(kept), f(tc, tn), on, f(oc, on), cn, f(cc, cn),
                        f(tc + cc, tn + cn), " ".join(cw)])
            print(f"  {int(frac * 100):>3d}% 학습 {len(kept):3d}장 | 평가55 {f(tc, tn)} | 자기 미사용 {on:3d}장 {f(oc, on)}"
                  f" | 공통 {cn:2d}장 {f(cc, cn)} | 합계 {f(tc + cc, tn + cn)}" + (f" | 틀림 {' '.join(cw)}" if cw else ""))
    with open(RUNS / "G_추가평가.csv", "w", encoding="utf-8-sig", newline="") as fp:
        csv.writer(fp).writerows(out)
    print(f"\n저장: {RUNS / 'G_추가평가.csv'}")


if __name__ == "__main__":
    main()
