"""모델 1 비교 실험 B~H를 차례로 돌린다 (구체화 문서 7절). 실험 A는 baseline_hsv.py.

모든 실행은 같은 분할(splits/model1.csv)·같은 시드(42)를 쓴다.
결과는 docs/실험기록.csv에 한 줄씩, 실행마다 runs/<이름>/에 가중치·기록·평가 그림이 남는다.

실행: python experiments.py            (전부)
      python experiments.py C E        (고른 실험만)
"""

import subprocess
import sys
import time

from train import make_cfg, run

# (실험, 설정). finetune은 같은 모델·데이터의 feature 결과에서 이어서 학습한다
PLAN = [
    ("C", make_cfg(name="C_resnet18_feature", exp="C", model="resnet18", stage="feature")),
    ("C", make_cfg(name="C_resnet18_finetune", exp="C", model="resnet18", stage="finetune", init="C_resnet18_feature")),
    # [시작값] 처음부터 학습하는 작은 CNN은 더 오래: 최대 60 epoch, 10번 연속 안 오르면 멈춤
    ("B", make_cfg(name="B_smallcnn", exp="B", model="smallcnn", stage="all", epochs=60, patience=10)),
    ("D", make_cfg(name="D_vgg19bn_feature", exp="D", model="vgg19_bn", stage="feature")),
    ("D", make_cfg(name="D_vgg19bn_finetune", exp="D", model="vgg19_bn", stage="finetune", init="D_vgg19bn_feature")),
    ("E", make_cfg(name="E_resnet18_feature_direct", exp="E", model="resnet18", stage="feature", data="direct")),
    ("E", make_cfg(name="E_resnet18_finetune_direct", exp="E", model="resnet18", stage="finetune", data="direct",
                   init="E_resnet18_feature_direct")),
    # 실험 F는 특징 추출(C_resnet18_feature, 증강 basic)과 비교
    ("F", make_cfg(name="F_resnet18_feature_aug-none", exp="F", model="resnet18", stage="feature", aug="none")),
    ("F", make_cfg(name="F_resnet18_feature_aug-color", exp="F", model="resnet18", stage="feature", aug="color")),
    # 실험 H: 최적화 함수. C(Adam)와 같은 설정에 SGD+모멘텀 0.9 (수업 11주 전이학습 설정, lr 0.001)
    ("H", make_cfg(name="H_resnet18_feature_sgd", exp="H", model="resnet18", stage="feature", opt="sgd", lr=1e-3)),
    ("H", make_cfg(name="H_resnet18_finetune_sgd", exp="H", model="resnet18", stage="finetune", opt="sgd", lr=1e-3,
                   init="H_resnet18_feature_sgd")),
]

# 실험 G: 데이터 양. 평가는 고정, 학습 데이터만 묶음 단위로 줄인다. 시드마다 뽑히는 묶음과 초기값이 달라진다
G_FRACS = [0.25, 0.5, 0.75, 1.0]
G_SEEDS = [42, 7, 123]  # [시작값] 시드 3개
for _frac in G_FRACS:
    for _seed in G_SEEDS:
        PLAN.append(("G", make_cfg(name=f"G_frac{int(_frac * 100)}_s{_seed}", exp="G", model="resnet18",
                                   stage="feature", frac=_frac, seed=_seed)))


def plot_g() -> None:
    """실험 G 결과를 '학습 데이터 비율 → 평가 정확도' 그림으로 (시드 평균과 최소~최대)."""
    import json

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from common import RUNS
    from evaluate import plt as _plt  # noqa: F401  한글 글꼴 설정을 같이 쓰려고 불러온다

    xs, means, lows, highs, ns = [], [], [], [], []
    for frac in G_FRACS:
        accs, n_train = [], []
        for seed in G_SEEDS:
            p = RUNS / f"G_frac{int(frac * 100)}_s{seed}" / "result.json"
            if p.exists():
                r = json.loads(p.read_text(encoding="utf-8"))
                accs.append(r["test_acc"])
                n_train.append(r["n_train"])
        if accs:
            xs.append(frac * 100)
            means.append(sum(accs) / len(accs))
            lows.append(min(accs))
            highs.append(max(accs))
            ns.append(round(sum(n_train) / len(n_train)))
    if not xs:
        return
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(xs, means, marker="o", label="평가 정확도(시드 평균)")
    ax.fill_between(xs, lows, highs, alpha=0.2, label="시드별 최소~최대")
    for x, m, n in zip(xs, means, ns):
        ax.annotate(f"{n}장", (x, m), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xlabel("학습 데이터 비율(%)")
    ax.set_ylabel("평가 정확도")
    ax.set_title("실험 G: 데이터 양 (ResNet18 특징 추출)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RUNS / "G_데이터양.png", dpi=120)
    plt.close(fig)
    print(f"그림: {RUNS / 'G_데이터양.png'}")


def main() -> None:
    want = set(sys.argv[1:])
    plan = [(e, c) for e, c in PLAN if not want or e in want]
    print(f"실행 {len(plan)}개: " + ", ".join(c["name"] for _, c in plan))
    t0 = time.time()
    summary = []
    for i, (exp, cfg) in enumerate(plan, 1):
        print(f"\n[{i}/{len(plan)}] {cfg['name']}")
        r = run(cfg)
        summary.append((cfg["name"], r["best_val_acc"], r["best_epoch"], r["test_acc"], r["seconds"]))
        # 평가 그림(혼동행렬·Grad-CAM)은 별도 프로세스로 만든다
        subprocess.run([sys.executable, "evaluate.py", "--name", cfg["name"]], check=False,
                       stdout=subprocess.DEVNULL)
    print(f"\n끝 ({time.time() - t0:.0f}초)")
    print(f"{'실행':34s} {'검증':>6s} {'epoch':>6s} {'평가':>6s} {'시간':>6s}")
    for name, v, ep, t, s in summary:
        print(f"{name:34s} {v:6.3f} {ep:6d} {t:6.3f} {s:6.0f}")
    if any(e == "G" for e, _ in plan):
        plot_g()


if __name__ == "__main__":
    main()
