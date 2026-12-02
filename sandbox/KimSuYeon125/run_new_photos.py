"""새 사진의 육안 라벨로 개인 폴더에서 모델 1 예비 실험을 실행한다."""

import argparse
import csv
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'data'
REVIEW = HERE / 'label_review'
OUTPUT = HERE / 'new_photo_results'

# 번호는 검토용 사진 목록과 같다. 같은 잎으로 보이는 사진은 함께 분할한다.
GROUPS = (
    (0, 'train', (*range(1, 9), *range(29, 37))),
    (0, 'train', (*range(12, 20), 27, 28)),
    (0, 'val', (20, 21, 22)),
    (0, 'val', (82, 83, 86)),
    (0, 'test', tuple(range(90, 95))),
    (0, 'test', tuple(range(95, 101))),
    (1, 'test', (9, 10, 11)),
    (1, 'val', (24, 25)),
    (1, 'train', (37, 38)),
    (1, 'train', tuple(range(39, 51))),
    (1, 'test', tuple(range(51, 60))),
    (1, 'train', (60, 62, 63, 64, 65, 67, 68, 69, 70, 71, 72, 74)),
    (1, 'val', tuple(range(75, 81))),
    (1, 'train', (87, 88, 89)),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=['prepare', 'hsv', 'resnet18'])
    args = parser.parse_args()
    photos = sorted(DATA.glob('*.jpg'))
    with (REVIEW / 'labels.csv').open(encoding='utf-8-sig', newline='') as stream:
        reviewed = [row['filename'] for row in csv.DictReader(stream)]
    if [path.name for path in photos] != reviewed or len(photos) != 100:
        raise ValueError('검토한 사진 목록과 현재 사진이 다릅니다.')

    labels = {}
    for group, (label, split, numbers) in enumerate(GROUPS, 1):
        for number in numbers:
            if number in labels:
                raise ValueError(f'사진 {number}가 여러 묶음에 들어 있습니다.')
            labels[number] = (label, f'leaf-{group:02}', split)

    OUTPUT.mkdir(exist_ok=True)
    rows = [(path.name, *labels[number]) for number, path in enumerate(photos, 1) if number in labels]
    with (OUTPUT / 'model1.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['path', 'label', 'source', 'group', 'split'])
        writer.writerows((name, label, '직접촬영', group, split) for name, label, group, split in rows)
    with (OUTPUT / 'reviewed_labels.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['number', 'filename', 'label', 'group', 'split'])
        for number, photo in enumerate(photos, 1):
            writer.writerow([number, photo.name, *labels.get(number, ('애매함', '', ''))])
    print(Counter((split, label) for _, label, _, split in rows), flush=True)

    if args.experiment == 'prepare':
        return

    import torch
    import common

    torch.hub.set_dir(str(HERE / '.venv' / 'torch-cache' / 'hub'))

    # 복사본의 원본 코드를 유지하고 이번 실행의 입출력만 개인 폴더로 지정한다.
    common.SPLITS = OUTPUT
    common.RUNS = OUTPUT / 'runs'
    common.LOG_CSV = OUTPUT / '실험기록.csv'
    if args.experiment == 'hsv':
        from baseline_hsv import main as run_baseline

        run_baseline()
    else:
        from train import make_cfg, run

        result = run(make_cfg(name='resnet18_new_photos', exp='E', model='resnet18', stage='feature', data='direct'))
        print({key: result[key] for key in ('best_val_acc', 'test_acc', 'best_epoch')})


if __name__ == '__main__':
    main()
