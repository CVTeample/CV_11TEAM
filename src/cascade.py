"""겹쳐 보기(cascade): 모델 1(초록잎인가) → 모델 2(단풍인가)로 최종 판정 + 애매함 표시.

판정 순서 (구체화 문서 5절, 4단계 애매함 표시)
1. 모델 1의 '초록 아님' 확률 p1
   - p1 < 하한 → 초록잎 (끝)
   - 하한 ≤ p1 ≤ 상한 → 애매함 (참고로 모델 2 결과도 같이 보여 준다)
   - p1 > 상한 → 모델 2로
2. 모델 2의 '단풍 아님' 확률 p2
   - p2 < 하한 → 단풍 / 범위 안 → 애매함 / p2 > 상한 → 단풍 아님

애매함 범위는 runs/<실행 이름>/ambiguity.json에서 읽는다(ambiguity.py가 검증 데이터로 만듦).
파일이 없으면 0.3~0.7 [시작값]. 최종 모델 2도 검증에서 틀린 사진이 없어 시작값 0.3~0.7을 쓴다(검증 단풍 아님 2장).

사용(확인용): python -I src/cascade.py 사진1.jpg 사진2.jpg ...
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RUNS, load_image  # noqa: E402
from predict import DEFAULT_RUN, Predictor  # noqa: E402

MODEL2_RUN = "M2_effb0_finetune_s42"  # 최종 모델 2 (model2.py, 12-06). 임시였던 것은 T2_tmp_effb0_feature
MODEL2_CLASSES = ["단풍", "단풍 아님"]
DEFAULT_BAND = (0.3, 0.7)  # [시작값] 범위 파일이 없을 때


def read_band(run: str):
    f = RUNS / run / "ambiguity.json"
    if f.exists():
        d = json.loads(f.read_text(encoding="utf-8"))
        return d["low"], d["high"]
    return DEFAULT_BAND


def mean_probs(ps: list) -> dict:
    """여러 장의 {클래스: 확률}을 클래스마다 평균낸다."""
    return {k: sum(p[k] for p in ps) / len(ps) for k in ps[0]}


class Cascade:
    """사진 경로 → 최종 판정과 단계별 확률."""

    def __init__(self, run1: str = DEFAULT_RUN, run2: str = MODEL2_RUN):
        self.m1 = Predictor(run1)
        self.m2 = Predictor(run2, MODEL2_CLASSES)
        self.band1, self.band2 = read_band(run1), read_band(run2)
        self.run1, self.run2 = run1, run2

    def __call__(self, path) -> dict:
        """사진 경로 하나 → 판정."""
        return self.images([load_image(Path(path))])

    def images(self, ims: list) -> dict:
        """PIL 사진 여러 장(영상 프레임) → 판정. 확률은 프레임 평균으로 내고, 규칙은 사진 한 장과 같다."""
        p1s = mean_probs([self.m1.image(im) for im in ims])
        p1 = p1s["초록 아님"]
        lo1, hi1 = self.band1
        out = {"모델1": p1s, "모델2": None, "모델2_참고용": False}
        if p1 < lo1:
            out["판정"] = "초록잎"
            return out
        # 초록 아님이거나 애매하면 모델 2도 돌린다 (애매할 때는 참고용, 최종 판정에 안 씀)
        p2s = mean_probs([self.m2.image(im) for im in ims])
        out["모델2"] = p2s
        out["모델2_참고용"] = p1 <= hi1
        if p1 <= hi1:
            out["판정"] = "애매함"
            out["이유"] = f"초록잎인지 확실하지 않음 (초록 아님 확률 {p1:.2f}, 범위 {lo1}~{hi1})"
            return out
        p2 = p2s["단풍 아님"]
        lo2, hi2 = self.band2
        if p2 < lo2:
            out["판정"] = "단풍"
        elif p2 > hi2:
            out["판정"] = "단풍 아님"
        else:
            out["판정"] = "애매함"
            out["이유"] = f"단풍인지 확실하지 않음 (단풍 아님 확률 {p2:.2f}, 범위 {lo2}~{hi2})"
        return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    p.add_argument("--run1", default=DEFAULT_RUN)
    p.add_argument("--run2", default=MODEL2_RUN)
    a = p.parse_args()
    c = Cascade(a.run1, a.run2)
    print(f"모델 1 {a.run1} 범위 {c.band1}, 모델 2 {a.run2} 범위 {c.band2}")
    for img in a.images:
        r = c(img)
        m2 = f", 단풍 아님 {r['모델2']['단풍 아님']:.2f}" if r["모델2"] else ""
        print(f"{Path(img).name}: {r['판정']}  (초록 아님 {r['모델1']['초록 아님']:.2f}{m2})")


if __name__ == "__main__":
    main()
