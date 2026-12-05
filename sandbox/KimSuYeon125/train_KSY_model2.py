"""개인 모델 2 실험. 개인 사진 사본과 torchvision만 사용한다."""

import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

HERE = Path(__file__).resolve().parent
PHOTOS = HERE / "KSY_모델2_라벨검토" / "재분류_복사본"
RUNS = HERE / "runs" / "KSY_model2_seed42"
CLASSES = ("단풍", "단풍아님")
SEED = 42
EPOCHS = 60
PATIENCE = 10
BUILDERS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
    "mobilenet_v3_small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
}


def split_rows():
    """같은 잎 묶음을 유지하면서 클래스별 6:2:2에 가까운 분할을 고른다."""
    grouped = defaultdict(list)
    with (PHOTOS / "labels.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["label"] == "예외(X)":
                continue
            label = CLASSES.index(row["label"])
            path = PHOTOS / CLASSES[label] / row["filename"]
            if not path.is_file() or not row["group"]:
                raise ValueError(f"사진이나 잎 묶음 정보가 없습니다: {path}")
            grouped[row["group"]].append((path, label))
    groups = sorted(grouped)
    sizes = [tuple(sum(y == label for _, y in grouped[g]) for label in range(2)) for g in groups]
    totals = [sum(size[label] for size in sizes) for label in range(2)]
    rng = random.Random(SEED)
    best = None
    for _ in range(6000):
        assignment = rng.choices(range(3), weights=(6, 2, 2), k=len(groups))
        counts = [[0, 0] for _ in range(3)]
        for split, size in zip(assignment, sizes):
            for label in range(2):
                counts[split][label] += size[label]
        if any(not count for row in counts for count in row):
            continue
        score = sum(
            ((counts[split][label] - totals[label] * ratio) / totals[label]) ** 2
            for split, ratio in enumerate((0.6, 0.2, 0.2))
            for label in range(2)
        )
        if best is None or score < best[0]:
            best = score, assignment, counts
    if best is None:
        raise ValueError("두 클래스를 모두 포함하는 분할을 만들지 못했습니다.")
    sets = [[] for _ in range(3)]
    for group, split in zip(groups, best[1]):
        sets[split].extend((p, label, group) for p, label in grouped[group])
    return sets, best[2]


class LeafPhotos(Dataset):
    def __init__(self, rows, train):
        self.images = []
        normalize = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        operations = (
            [transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
             transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
             transforms.RandomRotation(20), transforms.ColorJitter(brightness=0.1, contrast=0.1)]
            if train else [transforms.Resize(256), transforms.CenterCrop(224)]
        )
        self.transform = transforms.Compose(operations + [transforms.ToTensor(), normalize])
        for path, label, _ in rows:
            with Image.open(path) as file:
                image = ImageOps.exif_transpose(file).convert("RGB")
                scale = min(1.0, 320 / min(image.size))
                if scale < 1:
                    image = image.resize(tuple(round(n * scale) for n in image.size), Image.Resampling.BICUBIC)
                self.images.append((image, label))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image, label = self.images[index]
        return self.transform(image), label


@torch.inference_mode()
def measure(model, loader, loss_fn):
    model.eval()
    matrix = torch.zeros((2, 2), dtype=torch.long)
    loss = 0.0
    for x, y in loader:
        scores = model(x)
        loss += loss_fn(scores, y).item() * len(y)
        matrix += torch.bincount(2 * y + scores.argmax(1), minlength=4).reshape(2, 2)
    tp = matrix.diag()
    f1 = 2 * tp / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    return f1.mean().item(), loss / len(loader.dataset), matrix.tolist()


def train_one(name, sets, counts, output):
    """검증 macro F1과 검증 손실로 가중치를 고른 뒤 평가를 한 번 수행한다."""
    random.seed(SEED)
    torch.manual_seed(SEED)
    builder, weights = BUILDERS[name]
    model = builder(weights=weights)
    model.requires_grad_(False)
    if name == "resnet18":
        model.fc = nn.Linear(model.fc.in_features, 2)
        head = model.fc
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
        head = model.classifier
        head.requires_grad_(True)
    loaders = [DataLoader(LeafPhotos(rows, i == 0), batch_size=16, shuffle=i == 0,
                          generator=torch.Generator().manual_seed(SEED), num_workers=0)
               for i, rows in enumerate(sets)]
    weights = torch.tensor(counts[0], dtype=torch.float)
    loss_fn = nn.CrossEntropyLoss(weight=weights.sum() / (2 * weights))
    optimizer = torch.optim.Adam(head.parameters(), lr=0.001)
    output.mkdir(exist_ok=False)
    best = (-1.0, float("-inf"))
    best_epoch = 0
    start = time.perf_counter()
    with (output / "history.csv").open("w", encoding="utf-8", newline="") as stream:
        history = csv.writer(stream)
        history.writerow(("epoch", "val_macro_f1", "val_loss"))
        for epoch in range(1, EPOCHS + 1):
            model.eval()
            head.train()
            for x, y in loaders[0]:
                optimizer.zero_grad()
                loss_fn(model(x), y).backward()
                optimizer.step()
            f1, loss, _ = measure(model, loaders[1], loss_fn)
            history.writerow((epoch, f1, loss))
            stream.flush()
            if (f1, -loss) > best:
                best, best_epoch = (f1, -loss), epoch
                torch.save(model.state_dict(), output / "best.pth")
            print(f"{name} {epoch}/{EPOCHS}: val macro F1={f1:.3f}, best={best[0]:.3f}", flush=True)
            if epoch - best_epoch >= PATIENCE:
                break
    model.load_state_dict(torch.load(output / "best.pth", weights_only=True))
    test_f1, _, matrix = measure(model, loaders[2], loss_fn)
    correct = sum(matrix[i][i] for i in range(2))
    cfg = dict(model=name, stage="feature", aug="basic", view="crop", gray=False,
               task="model2_autumn_color", label_order=list(CLASSES), seed=SEED,
               epochs=EPOCHS, patience=PATIENCE, lr=0.001, batch=16, optimizer="Adam")
    result = dict(cfg=cfg, best_epoch=best_epoch, epochs_run=epoch, val_macro_f1=best[0],
                  test_macro_f1=test_f1, test_accuracy=correct / len(sets[2]), test_correct=correct,
                  test_total=len(sets[2]), confusion_matrix=matrix, seconds=time.perf_counter() - start)
    for filename, content in (("config.json", cfg), ("result.json", result)):
        (output / filename).write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")
    print(result, flush=True)


def main():
    requested = sys.argv[1:] or list(BUILDERS)
    if any(name not in BUILDERS for name in requested):
        raise SystemExit(f"모델 이름: {', '.join(BUILDERS)}")
    torch.set_num_threads(4)
    torch.hub.set_dir(str(HERE / ".venv" / "torch-cache" / "hub"))
    sets, counts = split_rows()
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / "split.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split", "filename", "label", "group"))
        for split, rows in zip(("train", "val", "test"), sets):
            writer.writerows((split, path.name, CLASSES[label], group) for path, label, group in rows)
    print(f"train/val/test (단풍, 단풍아님): {counts}", flush=True)
    for name in requested:
        train_one(name, sets, counts, RUNS / name)


if __name__ == "__main__":
    main()
