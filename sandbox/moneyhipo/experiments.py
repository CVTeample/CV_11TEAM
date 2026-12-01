"""모델 1 비교 실험 B~F를 차례로 돌린다 (구체화 문서 7절). 실험 A는 baseline_hsv.py.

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
]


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


if __name__ == "__main__":
    main()
