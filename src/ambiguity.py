"""애매함 표시: 모델 1의 '초록 아님' 확률이 가운데 범위에 들면 '애매함'으로 표시한다.

범위 [하한, 상한]은 검증 데이터로 정한다(평가 데이터는 확인만).
- 후보 범위: 0.5를 가운데로 폭을 넓혀 가며(0.4~0.6, 0.3~0.7, ...) 검증 사진의 확률을 본다
- 고르는 규칙 [시작값]: 검증에서 틀린 사진이 모두 범위 안에 들어오는 가장 좁은 범위.
  틀린 사진이 없으면 0.3~0.7을 쓴다
- 라벨을 정하지 못한 사진(data/애매함, 학습에 안 씀)이 범위 안에 드는지도 참고로 본다

결과: results/애매함_범위.md, results/애매함_확률.csv, runs/<데모 모델>/ambiguity.json (웹앱이 읽음)
사용: python -I src/ambiguity.py
"""
import csv
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, HERE, RUNS, device  # noqa: E402
from dataset import LeafDataset, read_split, select, transform_for  # noqa: E402
from models import build_model  # noqa: E402
from train import predict  # noqa: E402

DEMO_RUN = "N_effb0_finetune_direct_ep60"  # 데모 모델(실험 N, 시드 42). R8·R11 결정
SEED_RUNS = [DEMO_RUN, DEMO_RUN + "_s7", DEMO_RUN + "_s123"]
HALF_WIDTHS = [0.1, 0.2, 0.3, 0.4, 0.45]  # 범위 = 0.5 ± 이 값
DEFAULT_HALF = 0.2  # [시작값] 검증에서 틀린 사진이 없을 때 쓰는 범위 0.3~0.7
OUT = HERE / "results"


def load(run):
    cfg = json.loads((RUNS / run / "config.json").read_text(encoding="utf-8"))
    m = build_model(cfg["model"], pretrained=False, head_dropout=cfg.get("head_dropout", 0.0))
    m.load_state_dict(torch.load(RUNS / run / "best.pth", map_location="cpu"))
    return m.to(device()).eval(), cfg


def probs_for(model, cfg, rows):
    dl = DataLoader(LeafDataset(rows, transform_for(cfg, False)), batch_size=64, num_workers=0)
    ys, ps, pr, _ = predict(model, dl, device())
    return ys, ps, pr


def band_stats(ys, pr, half):
    """범위 안(애매함) 장수, 범위 밖 정확도, 범위 밖에서 틀린 장수."""
    lo, hi = 0.5 - half, 0.5 + half
    inside = [lo <= p <= hi for p in pr]
    out = [(y, int(p > 0.5)) for y, p, i in zip(ys, pr, inside) if not i]
    wrong_out = sum(y != p for y, p in out)
    acc_out = 1 - wrong_out / len(out) if out else float("nan")
    return sum(inside), acc_out, wrong_out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = read_split("model1")
    sets = {"val": select(rows, "val", "direct"), "test": select(rows, "test", "direct")}
    # 라벨을 못 정한 사진: 정답이 없다. 손실 계산이 돌도록 라벨 칸은 임시로 0 (확률만 본다)
    amb = [{"path": str(p.relative_to(DATA)).replace("\\", "/"), "label": "0"}
           for p in sorted((DATA / "애매함").glob("*.jpg"))]

    lines, csv_rows, chosen = [], [], None
    for run in SEED_RUNS:
        model, cfg = load(run)
        res = {k: probs_for(model, cfg, v) for k, v in sets.items()}
        _, _, amb_pr = probs_for(model, cfg, amb)
        for k, (ys, ps, pr) in res.items():
            for r, y, p in zip(sets[k], ys, pr):
                csv_rows.append({"run": run, "set": k, "path": r["path"], "label": y, "p_초록아님": f"{p:.4f}"})
        for r, p in zip(amb, amb_pr):
            csv_rows.append({"run": run, "set": "애매함", "path": r["path"], "label": "", "p_초록아님": f"{p:.4f}"})

        vy, _, vpr = res["val"]
        val_wrong = [p for y, p in zip(vy, vpr) if y != int(p > 0.5)]
        # 검증에서 틀린 사진이 모두 들어오는 가장 좁은 범위, 없으면 기본값
        need = max((abs(p - 0.5) for p in val_wrong), default=None)
        half = next((h for h in HALF_WIDTHS if need is not None and h >= need), None) if need is not None else DEFAULT_HALF
        if half is None:
            half = HALF_WIDTHS[-1]
        if run == DEMO_RUN:
            chosen = half

        lines.append(f"### {run}")
        lines.append(f"- 검증에서 틀린 사진 {len(val_wrong)}장, 그 확률: "
                     + (", ".join(f"{p:.3f}" for p in val_wrong) or "없음") + f" → 고른 범위 {0.5 - half:.2f}~{0.5 + half:.2f}")
        lines.append("| 범위 | 검증: 애매함 장수 / 범위 밖 정확도 / 범위 밖 오답 | 평가: 애매함 장수 / 범위 밖 정확도 / 범위 밖 오답 | 라벨 못 정한 7장 중 애매함 |")
        lines.append("|---|---|---|---|")
        for h in HALF_WIDTHS:
            v = band_stats(*res["val"][::2], h)
            t = band_stats(*res["test"][::2], h)
            a = sum(0.5 - h <= p <= 0.5 + h for p in amb_pr)
            lines.append(f"| {0.5 - h:.2f}~{0.5 + h:.2f} | {v[0]}/{len(vy)} · {v[1]:.3f} · {v[2]} | "
                         f"{t[0]}/{len(res['test'][0])} · {t[1]:.3f} · {t[2]} | {a}/{len(amb_pr)} |")
        lines.append("- 라벨 못 정한 사진의 확률: " + ", ".join(f"{Path(r['path']).stem[-6:]} {p:.2f}" for r, p in zip(amb, amb_pr)))
        lines.append("")

    lo, hi = round(0.5 - chosen, 2), round(0.5 + chosen, 2)
    (RUNS / DEMO_RUN / "ambiguity.json").write_text(
        json.dumps({"low": lo, "high": hi, "rule": "검증 오답이 모두 들어오는 가장 좁은 범위, 없으면 0.3~0.7 [시작값]"},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    head = [f"# 애매함 범위 (모델 1, 데모 모델 `{DEMO_RUN}`)", "",
            f"**데모에 쓰는 범위: 초록 아님 확률 {lo}~{hi}이면 '애매함'** (규칙은 `ambiguity.py` 맨 위 [시작값]).",
            "검증 53장으로 정하고 평가 55장은 확인만 했다. 시드 7·123 모델은 참고.", ""]
    OUT.mkdir(exist_ok=True)
    (OUT / "애매함_범위.md").write_text("\n".join(head + lines), encoding="utf-8")
    with open(OUT / "애매함_확률.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    print("\n".join(head + lines))


if __name__ == "__main__" and "--model2" not in sys.argv:
    main()


# ---------------------------------------------------------------------------
# 모델 2 애매함 범위 (12-06, 최종 모델 2가 정해진 뒤). 같은 규칙을 '단풍 아님' 확률에 쓴다.
# 사용: python -I src/ambiguity.py --model2
M2_DEMO = "M2_effb0_finetune_s42"  # src/results/모델2_선택.json과 같게
M2_SEEDS = [M2_DEMO, "M2_effb0_finetune_s7", "M2_effb0_finetune_s123"]


def main_model2():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = read_split("model2")
    sets = {"val": select(rows, "val", "direct"), "test": select(rows, "test", "direct")}
    lines, chosen = [], None
    for run in M2_SEEDS:
        model, cfg = load(run)
        res = {k: probs_for(model, cfg, v) for k, v in sets.items()}
        vy, _, vpr = res["val"]
        val_wrong = [p for y, p in zip(vy, vpr) if y != int(p > 0.5)]
        need = max((abs(p - 0.5) for p in val_wrong), default=None)
        half = DEFAULT_HALF if need is None else next((h for h in HALF_WIDTHS if h >= need), HALF_WIDTHS[-1])
        if run == M2_DEMO:
            chosen = half
        lines.append(f"### {run}")
        lines.append(f"- 검증에서 틀린 사진 {len(val_wrong)}장 → 범위 {0.5 - half:.2f}~{0.5 + half:.2f}"
                     + (" (틀린 사진이 없어 시작값)" if need is None else ""))
        for k, (ys, _, pr) in res.items():
            lines.append(f"- {k} 단풍 아님 확률: 단풍 사진 " + ", ".join(f"{p:.2f}" for y, p in zip(ys, pr) if y == 0)
                         + " / 단풍 아님 사진 " + ", ".join(f"{p:.2f}" for y, p in zip(ys, pr) if y == 1))
        lines.append("")
    lo, hi = round(0.5 - chosen, 2), round(0.5 + chosen, 2)
    (RUNS / M2_DEMO / "ambiguity.json").write_text(
        json.dumps({"low": lo, "high": hi, "rule": "검증 오답이 모두 들어오는 가장 좁은 범위, 없으면 0.3~0.7 [시작값]"},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    head = [f"# 애매함 범위 (모델 2, 데모 모델 `{M2_DEMO}`)", "",
            f"**데모에 쓰는 범위: 단풍 아님 확률 {lo}~{hi}이면 '애매함'.** 규칙은 모델 1과 같다(검증 오답이 모두 들어오는 가장 좁은 범위, 없으면 0.3~0.7 [시작값]).",
            "검증 23장(단풍 아님 2장)이라 범위를 데이터로 정할 근거가 약하다. 평가는 확인만 했다.", ""]
    (OUT / "애매함_범위_모델2.md").write_text("\n".join(head + lines), encoding="utf-8")
    print("\n".join(head + lines))


if __name__ == "__main__" and "--model2" in sys.argv:
    main_model2()
