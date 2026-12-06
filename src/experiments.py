"""모델 1 비교 실험 B~J를 차례로 돌린다 (구체화 문서 7절). 실험 A는 baseline_hsv.py.

모든 실행은 같은 분할(splits/model1.csv)을 쓰고, 시드 3개(42·7·123)로 돌려 평균±표준편차를 runs/요약.csv에 낸다.
결과는 docs/실험기록.csv에 한 줄씩, 실행마다 runs/<이름>/에 가중치·기록·평가 그림이 남는다.

실행: python experiments.py            (전부)
      python experiments.py C E        (고른 실험만)
"""

import subprocess
import sys
import time

from train import make_cfg, run

# 주요 실험은 시드 3개로 돌려 평균±표준편차로 본다. 시드 42는 이름 그대로, 나머지는 이름 뒤에 _s7, _s123
SEEDS = [42, 7, 123]  # [시작값]

# (실험, 기본 이름, 설정, 이어서 학습할 기본 이름). finetune은 같은 시드의 feature 결과에서 이어서 학습한다
BASE = [
    ("C", "C_resnet18_feature", dict(model="resnet18", stage="feature"), None),
    ("C", "C_resnet18_finetune", dict(model="resnet18", stage="finetune"), "C_resnet18_feature"),
    # [시작값] 처음부터 학습하는 작은 CNN은 더 오래: 최대 60 epoch, 10번 연속 안 오르면 멈춤
    ("B", "B_smallcnn", dict(model="smallcnn", stage="all", epochs=60, patience=10), None),
    ("D", "D_vgg19bn_feature", dict(model="vgg19_bn", stage="feature"), None),
    ("D", "D_vgg19bn_finetune", dict(model="vgg19_bn", stage="finetune"), "D_vgg19bn_feature"),
    ("E", "E_resnet18_feature_direct", dict(model="resnet18", stage="feature", data="direct"), None),
    ("E", "E_resnet18_finetune_direct", dict(model="resnet18", stage="finetune", data="direct"), "E_resnet18_feature_direct"),
    # 실험 F는 특징 추출(C_resnet18_feature, 증강 basic)과 비교
    ("F", "F_resnet18_feature_aug-none", dict(model="resnet18", stage="feature", aug="none"), None),
    ("F", "F_resnet18_feature_aug-color", dict(model="resnet18", stage="feature", aug="color"), None),
    # 실험 H: 최적화 함수. C(Adam)와 같은 설정에 SGD+모멘텀 0.9. lr 0.001은 수업 11주 설정,
    # SGD는 보통 Adam보다 학습률이 커야 해서 0.01도 같이 본다
    ("H", "H_resnet18_feature_sgd", dict(model="resnet18", stage="feature", opt="sgd", lr=1e-3), None),
    ("H", "H_resnet18_finetune_sgd", dict(model="resnet18", stage="finetune", opt="sgd", lr=1e-3), "H_resnet18_feature_sgd"),
    ("H", "H_resnet18_feature_sgd-lr0.01", dict(model="resnet18", stage="feature", opt="sgd", lr=1e-2), None),
    # 실험 I: 흑백 입력. 색을 빼도 잘 맞히면 모델이 색이 아니라 모양·배경을 보고 있다는 뜻
    ("I", "I_resnet18_feature_gray", dict(model="resnet18", stage="feature", gray=True), None),
    # 실험 J: 평가 때 가운데를 자르지 않고 사진 전체를 줄임 (가장자리만 물든 잎이 잘리지 않게)
    ("J", "J_resnet18_feature_full", dict(model="resnet18", stage="feature", view="full"), None),
    # 실험 K: 과적합 억제. 미세조정에서 검증 손실이 3 epoch 뒤 다시 올라서, 드롭아웃 0.3 + 가중치 감쇠 1e-4 [시작값]
    ("K", "K_resnet18_finetune_reg", dict(model="resnet18", stage="finetune", head_dropout=0.3, wd=1e-4),
     "C_resnet18_feature"),
    # 실험 L: 긴 학습. 특징 추출이 30/30 epoch에서도 오르는 중이어서 최대 60 epoch, 10번 참음 [시작값]
    ("L", "L_resnet18_feature_ep60", dict(model="resnet18", stage="feature", epochs=60, patience=10), None),
    # 실험 M: 가벼운 모델 (데모 노트북 CPU 속도와 함께 비교, 속도는 speed.py)
    ("M", "M_mobilenetv3s_feature", dict(model="mobilenet_v3_small", stage="feature"), None),
    ("M", "M_mobilenetv3s_finetune", dict(model="mobilenet_v3_small", stage="finetune"), "M_mobilenetv3s_feature"),
    ("M", "M_effb0_feature", dict(model="efficientnet_b0", stage="feature"), None),
    ("M", "M_effb0_finetune", dict(model="efficientnet_b0", stage="finetune"), "M_effb0_feature"),
    # 실험 N: 후보 다시 비교. 1~3단계 결론(웹 사진을 빼면 평가가 높음 E, 긴 학습이 안정적 L)을 합쳐
    # 직접 촬영만 + 최대 60 epoch·10번 참음으로 ResNet18 / MobileNetV3-Small / EfficientNet-B0
    ("N", "N_resnet18_feature_direct_ep60",
     dict(model="resnet18", stage="feature", data="direct", epochs=60, patience=10), None),
    ("N", "N_resnet18_finetune_direct_ep60",
     dict(model="resnet18", stage="finetune", data="direct", epochs=60, patience=10), "N_resnet18_feature_direct_ep60"),
    ("N", "N_mobilenetv3s_feature_direct_ep60",
     dict(model="mobilenet_v3_small", stage="feature", data="direct", epochs=60, patience=10), None),
    ("N", "N_effb0_feature_direct_ep60",
     dict(model="efficientnet_b0", stage="feature", data="direct", epochs=60, patience=10), None),
    ("N", "N_effb0_finetune_direct_ep60",
     dict(model="efficientnet_b0", stage="finetune", data="direct", epochs=60, patience=10), "N_effb0_feature_direct_ep60"),
]


def seeded(name: str, seed: int) -> str:
    """시드 42는 원래 이름, 나머지는 _s<시드>를 붙인다 (웹앱 기본값 C_resnet18_feature를 그대로 쓰려고)."""
    return name if seed == 42 else f"{name}_s{seed}"


# 12-03 실험은 옛 기본값(최대 30 epoch·5번 참음)으로 돌렸다. 기본값이 60·10으로 바뀌었으므로
# 다시 돌려도 기록과 같은 설정이 되게 epoch·참음을 따로 적지 않은 실험은 30·5로 고정한다
OLD_STOP = dict(epochs=30, patience=5)

PLAN = []
for _seed in SEEDS:
    for _exp, _name, _kw, _init in BASE:
        PLAN.append((_exp, make_cfg(name=seeded(_name, _seed), exp=_exp, seed=_seed,
                                    init=seeded(_init, _seed) if _init else None, **{**OLD_STOP, **_kw})))

# 실험 G: 데이터 양. 평가는 고정, 학습 데이터만 묶음 단위로 줄인다. 시드마다 뽑히는 묶음과 초기값이 달라진다
G_FRACS = [0.25, 0.5, 0.75, 1.0]
G_SEEDS = [42, 7, 123]  # [시작값] 시드 3개
for _frac in G_FRACS:
    for _seed in G_SEEDS:
        PLAN.append(("G", make_cfg(name=f"G_frac{int(_frac * 100)}_s{_seed}", exp="G", model="resnet18",
                                   stage="feature", frac=_frac, seed=_seed, **OLD_STOP)))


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
    summarize()


def summarize() -> None:
    """주요 실험의 시드별 결과를 평균±표준편차로 모아 runs/요약.csv에 쓴다."""
    import json
    import statistics as st

    from common import RUNS

    out = ["실험,실행,시드 수,검증 macro F1 평균,표준편차,평가 정확도 평균,표준편차,평가 macro F1 평균,표준편차"]
    print(f"\n{'실행':34s} {'n':>2s} {'검증F1':>13s} {'평가정확도':>13s} {'평가F1':>13s}")
    for exp, name, _, _ in BASE:
        rs = []
        for seed in SEEDS:
            p = RUNS / seeded(name, seed) / "result.json"
            if p.exists():
                rs.append(json.loads(p.read_text(encoding="utf-8")))
        if not rs:
            continue

        def ms(key):
            v = [r[key] for r in rs if key in r]
            return (st.mean(v), st.pstdev(v)) if v else (float("nan"), float("nan"))

        (vf, vfs), (ta, tas), (tf, tfs) = ms("best_val_f1"), ms("test_acc"), ms("test_f1")
        out.append(f"{exp},{name},{len(rs)},{vf:.3f},{vfs:.3f},{ta:.3f},{tas:.3f},{tf:.3f},{tfs:.3f}")
        print(f"{name:34s} {len(rs):2d} {vf:.3f}±{vfs:.3f} {ta:.3f}±{tas:.3f} {tf:.3f}±{tfs:.3f}")
    (RUNS / "요약.csv").write_text("\n".join(out), encoding="utf-8-sig")


if __name__ == "__main__":
    main()
