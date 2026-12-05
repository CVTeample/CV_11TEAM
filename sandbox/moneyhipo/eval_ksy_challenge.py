"""수연 도전 사진 7장(12-04, 초록 덤불 위 단풍, 정답 모두 '초록 아님')을 실험 N 후보 모델 전부로 판정한다.

이 7장은 도전 사진 50장 계획과 별개라 R8 선택 규칙에는 쓰지 않는다(보고용).
수연 개인 예비 평가(sandbox/KimSuYeon125/.../도전 사진 1차 모델 예비 평가)와 결과가 달라서, 팀 모델 기준으로 확인한다.

결과: results/수연도전7장_N모델.md
사용: python -I sandbox/moneyhipo/eval_ksy_challenge.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HERE  # noqa: E402
from predict import Predictor  # noqa: E402

PHOTOS = sorted((HERE.parent / "KimSuYeon125" / "KSY_모델2_라벨검토" / "도전" / "수연_도전사진_2026-12-04").glob("*.jpg"))
BASES = ["N_effb0_finetune_direct_ep60", "N_effb0_feature_direct_ep60", "N_mobilenetv3s_feature_direct_ep60",
         "N_resnet18_feature_direct_ep60", "N_resnet18_finetune_direct_ep60"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    lines = ["# 수연 도전 사진 7장 × 실험 N 후보 모델 (정답 모두 초록 아님)", "",
             "칸 = 초록 아님 확률. 시드 42 / 7 / 123. 도전 사진 50장 계획과 별개라 R8 선택 규칙에는 쓰지 않는다(보고용).", "",
             "| 모델 | 맞힌 장수(시드 42 / 7 / 123) | " + " | ".join(p.stem[-3:] for p in PHOTOS) + " |",
             "|---|---|" + "---|" * len(PHOTOS)]
    for base in BASES:
        per_seed, cells = [], [[] for _ in PHOTOS]
        for sfx in ("", "_s7", "_s123"):
            pred = Predictor(base + sfx)
            ps = [pred(p)["초록 아님"] for p in PHOTOS]
            per_seed.append(sum(p > 0.5 for p in ps))
            for c, p in zip(cells, ps):
                c.append(p)
        lines.append(f"| {base.replace('_direct_ep60', '')} | {' / '.join(map(str, per_seed))} | "
                     + " | ".join("/".join(f"{x:.2f}" for x in c) for c in cells) + " |")
    out = HERE / "results" / "수연도전7장_N모델.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
