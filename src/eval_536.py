"""R7 마무리 (12-06): 1000038536(올리브색 경계 잎)을 예외(X)로 바꾼 뒤, 평가 55장에 넣은 결과와 뺀 결과를 둘 다 적는다.

분할은 다시 만들지 않는다(R7 합의: 분할 전체가 다시 섞이지 않게). 실험 N 후보 15개 실행으로 잰다.
사용: python -I src/eval_536.py → results/536_포함제외.md
"""
import json
import statistics
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HERE, RUNS, device  # noqa: E402
from dataset import LeafDataset, read_split, select, transform_for  # noqa: E402
from models import build_model  # noqa: E402
from train import predict  # noqa: E402

CANDS = ["N_resnet18_feature_direct_ep60", "N_resnet18_finetune_direct_ep60", "N_mobilenetv3s_feature_direct_ep60",
         "N_effb0_feature_direct_ep60", "N_effb0_finetune_direct_ep60"]
TARGET = "1000038536.jpg"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    test = select(read_split("model1"), "test", "direct")
    keep = [i for i, r in enumerate(test) if Path(r["path"]).name != TARGET]
    lines = ["# 1000038536 포함 / 제외 평가 (R7, 실험 N 후보, 시드 42·7·123 평균)", "",
             f"평가 55장 → 536을 빼면 {len(keep)}장. 라벨은 예외(X)로 바꿨고 분할은 그대로 뒀다.", "",
             "| 후보 | 55장 (536 포함, 정답 초록 아님) | 54장 (536 제외) | 536을 맞힌 시드 수 |", "|---|---|---|---|"]
    for base in CANDS:
        a55, a54, hit = [], [], 0
        for suf in ["", "_s7", "_s123"]:
            run = base + suf
            cfg = json.loads((RUNS / run / "config.json").read_text(encoding="utf-8"))
            m = build_model(cfg["model"], pretrained=False, head_dropout=cfg.get("head_dropout", 0.0))
            m.load_state_dict(torch.load(RUNS / run / "best.pth", map_location="cpu"))
            m.to(device()).eval()
            ys, ps, _, _ = predict(m, DataLoader(LeafDataset(test, transform_for(cfg, False)), batch_size=64), device())
            ok = [y == p for y, p in zip(ys, ps)]
            a55.append(sum(ok) / len(ok))
            a54.append(sum(ok[i] for i in keep) / len(keep))
            hit += [ok[i] for i in range(len(ok)) if i not in keep][0]
        lines.append(f"| {base} | {statistics.mean(a55):.3f} | {statistics.mean(a54):.3f} | {hit}/3 |")
    (HERE / "results" / "536_포함제외.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
