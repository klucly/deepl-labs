"""LR3. A ResNet-18 transfer-learning experiment.

Commands from the lab3 directory (the path is a local copy of Intel Image Classification):

    uv run python main.py train --data /path/to/dataset
    uv run python main.py analyze --data /path/to/dataset

train builds the split, runs the section 1–2 checks, trains seven runs, selects
a configuration on validation, and saves lab3_model.pt. It does not read test
images. analyze checks the logs against split.csv, computes the effects, checks
the selection, and only then evaluates test on CPU.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
import torchvision
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import (
    Compose,
    Normalize,
    RandomHorizontalFlip,
    RandomResizedCrop,
    Resize,
    ToTensor,
)

ROOT = Path(__file__).resolve().parent
CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
CLASS_TO_IDX = {name: index for index, name in enumerate(CLASSES)}
PARTS = ["train", "validation", "test"]
IMG_SIZE = 160
EPOCHS = 8
TRAIN_BATCH = 32
EVAL_BATCH = 64
TRAIN_SIZE = 200
N_TRAIN = 1200
STEPS_PER_EPOCH = math.ceil(N_TRAIN / TRAIN_BATCH)
OPTIMIZER_STEPS = EPOCHS * STEPS_PER_EPOCH
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
LR_HEAD = 3e-3
LR_LAYER4 = 3e-4
WEIGHT_DECAY = 1e-4
TOP_LEVEL = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"]
EVAL_MODULES = {
    "scratch": [],
    "frozen": ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"],
    "unfreeze": ["conv1", "bn1", "layer1", "layer2", "layer3"],
}
RUNS = [
    ("scratch", 1),
    ("frozen", 1),
    ("frozen", 2),
    ("frozen", 3),
    ("unfreeze", 1),
    ("unfreeze", 2),
    ("unfreeze", 3),
]
EXPECTED_SPLIT = {
    "buildings": {"train": (200, 1_996_761), "validation": (218, 4_837_323), "test": (219, 4_837_559)},
    "forest": {"train": (200, 2_032_625), "validation": (237, 5_276_962), "test": (237, 5_291_326)},
    "glacier": {"train": (200, 2_183_923), "validation": (276, 6_135_652), "test": (277, 6_157_250)},
    "mountain": {"train": (200, 1_950_345), "validation": (262, 5_789_535), "test": (263, 5_849_765)},
    "sea": {"train": (200, 1_987_613), "validation": (255, 5_655_068), "test": (255, 5_668_011)},
    "street": {"train": (200, 1_841_817), "validation": (250, 5_541_845), "test": (251, 5_547_533)},
}
EXPECTED_TOTALS = {
    "train": (1200, 11_993_084),
    "validation": (1498, 33_236_385),
    "test": (1502, 33_351_444),
}
EXPECTED_PARAMS = {
    "total": 11_179_590,
    "scratch": 11_179_590,
    "frozen": 3_078,
    "unfreeze": 8_396_806,
}
EXPECTED_GROUPS = {
    "scratch": [("all", LR_HEAD, 11_179_590)],
    "frozen": [("fc", LR_HEAD, 3_078)],
    "unfreeze": [("fc", LR_HEAD, 3_078), ("layer4", LR_LAYER4, 8_393_728)],
}
# params_changed, bn_changed; None means the module has no BatchNorm.
EXPECTED_UPDATES = {
    "frozen": {
        "conv1": (False, None),
        "bn1": (False, False),
        "layer1": (False, False),
        "layer2": (False, False),
        "layer3": (False, False),
        "layer4": (False, False),
        "fc": (True, None),
    },
    "unfreeze": {
        "conv1": (False, None),
        "bn1": (False, False),
        "layer1": (False, False),
        "layer2": (False, False),
        "layer3": (False, False),
        "layer4": (True, True),
        "fc": (True, None),
    },
}
BN_BUG_FORECAST = """\
Prediction before the run (frozen, model.train() instead of set_train_mode).
Frozen backbone parameters will not change. BatchNorm running statistics in the
backbone will change, including running_mean and running_var of layer1.0.bn1.
One train-loss curve would not show the buffer update, because the head is
trained either way.
"""


def json_ready(value):
    """Reduce a value to types json.dump can write."""
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_ready(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def yes_no(value: bool) -> str:
    return "yes" if value else "no"


def bn_word(value: bool | None) -> str:
    if value is None:
        return "no BN"
    return yes_no(value)


def print_grid(rows: list[list[str]]) -> None:
    widths = [0] * len(rows[0])
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    for row in rows:
        print(" ".join(cell.ljust(widths[index]) for index, cell in enumerate(row)))


def print_markdown_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [len(cell) for cell in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def emit(cells: list[str]) -> None:
        padded = [cell.ljust(widths[index]) for index, cell in enumerate(cells)]
        print("| " + " | ".join(padded) + " |")

    emit(headers)
    emit(["-" * width for width in widths])
    for row in rows:
        emit(row)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return "mps"
    processor = platform.processor()
    return processor or "cpu"


def git_metadata() -> dict:
    """Commit hash and a dirty flag. There may not be a commit yet."""

    def run(args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            args, cwd=ROOT, text=True, capture_output=True, check=False
        )

    revision = run(["git", "rev-parse", "HEAD"])
    status = run(["git", "status", "--porcelain"])
    commit = revision.stdout.strip() if revision.returncode == 0 else None
    dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    return {"commit": commit, "dirty": dirty}


def versions() -> dict:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "pillow": Image.__version__,
    }


def file_number(name: str) -> int:
    stem = Path(name).stem
    if not stem.isdigit():
        raise ValueError(f"Non-numeric file name: {name}")
    return int(stem)


def resolve_class_root(data_root: Path, split_name: str) -> Path:
    """Find the class folder in a Kaggle layout or a flat mirror."""
    candidates = [
        data_root / split_name / split_name,
        data_root / "data" / split_name / split_name,
        data_root / split_name,
        data_root / "data" / split_name,
    ]
    for candidate in candidates:
        if (candidate / CLASSES[0]).is_dir():
            return candidate
    joined = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Did not find {split_name}/<class>. Paths checked: {joined}")


def list_images(folder: Path) -> list[str]:
    names = [
        path.name
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() == ".jpg"
    ]
    return sorted(names)


def build_split(train_root: Path, test_root: Path) -> list[dict[str, str]]:
    """One Generator(0) for train, then a new one for seg_test."""
    rows: list[dict[str, str]] = []
    rng = np.random.default_rng(0)
    for label in CLASSES:
        files = list_images(train_root / label)
        index = np.arange(len(files))
        rng.shuffle(index)
        if len(files) < TRAIN_SIZE:
            raise RuntimeError(f"train/{label} has only {len(files)} files; need at least {TRAIN_SIZE}.")
        for position in index[:TRAIN_SIZE]:
            rows.append({"file": files[int(position)], "label": label, "part": "train"})

    rng = np.random.default_rng(0)
    for label in CLASSES:
        files = list_images(test_root / label)
        index = np.arange(len(files))
        rng.shuffle(index)
        cut = len(files) // 2
        for position in index[:cut]:
            rows.append({"file": files[int(position)], "label": label, "part": "validation"})
        for position in index[cut:]:
            rows.append({"file": files[int(position)], "label": label, "part": "test"})
    return rows


def write_split(rows: list[dict[str, str]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["file", "label", "part"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def read_split(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def split_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_stats(rows: list[dict[str, str]]) -> dict[str, dict[str, tuple[int, int]]]:
    stats = {label: {part: [0, 0] for part in PARTS} for label in CLASSES}
    seen: dict[str, str] = {}
    for row in rows:
        label = row["label"]
        part = row["part"]
        if label not in stats or part not in stats[label]:
            raise RuntimeError(f"Unknown split row: {row}")
        previous = seen.get(row["file"])
        if previous is not None:
            raise RuntimeError(f"File {row['file']} is in both {previous} and {part}.")
        seen[row["file"]] = part
        stats[label][part][0] += 1
        stats[label][part][1] += file_number(row["file"])
    return {
        label: {part: (counts[0], counts[1]) for part, counts in parts.items()}
        for label, parts in stats.items()
    }


def control_report(stats: dict[str, dict[str, tuple[int, int]]]) -> dict:
    cells = []
    matched = True
    for label in CLASSES:
        for part in PARTS:
            got = stats[label][part]
            expected = EXPECTED_SPLIT[label][part]
            same = got == expected
            matched = matched and same
            cells.append(
                {
                    "label": label,
                    "part": part,
                    "count": got[0],
                    "name_sum": got[1],
                    "expected_count": expected[0],
                    "expected_name_sum": expected[1],
                    "match": same,
                }
            )
    totals = {}
    totals_match = True
    for part in PARTS:
        count = sum(stats[label][part][0] for label in CLASSES)
        name_sum = sum(stats[label][part][1] for label in CLASSES)
        expected = EXPECTED_TOTALS[part]
        same = (count, name_sum) == expected
        totals_match = totals_match and same
        totals[part] = {
            "count": count,
            "name_sum": name_sum,
            "expected_count": expected[0],
            "expected_name_sum": expected[1],
            "match": same,
        }
    return {"cells": cells, "match": matched and totals_match, "totals": totals}


def print_control(report: dict) -> None:
    print("Split check (count / sum of names):")
    match_header = "match"
    print(f"{'class':<12} {'train':>22} {'validation':>22} {'test':>22} {match_header}")
    by_label: dict[str, dict[str, dict]] = {label: {} for label in CLASSES}
    for cell in report["cells"]:
        by_label[cell["label"]][cell["part"]] = cell
    for label in CLASSES:
        chunks = []
        row_ok = True
        for part in PARTS:
            cell = by_label[label][part]
            row_ok = row_ok and cell["match"]
            chunks.append(f"{cell['count']} / {cell['name_sum']}")
        print(
            f"{label:<12} {chunks[0]:>22} {chunks[1]:>22} {chunks[2]:>22} "
            f"{yes_no(row_ok):<{len(match_header)}}"
        )
    for part in PARTS:
        total = report["totals"][part]
        print(
            f"total {part}: {total['count']} / {total['name_sum']} "
            f"(expected {total['expected_count']} / {total['expected_name_sum']}) {yes_no(total['match'])}"
        )
    print(f"All 18 cells and three totals match: {yes_no(report['match'])}")
    print("No file is in two parts: yes")


class SplitImages(Dataset):
    """Rows of split.csv in file order. part=test is allowed only in analyze."""

    def __init__(
        self,
        rows: list[dict[str, str]],
        train_root: Path,
        test_root: Path,
        transform,
        *,
        allow_test: bool,
    ) -> None:
        if any(row["part"] == "test" for row in rows) and not allow_test:
            raise RuntimeError("Only the analyze command loads test images.")
        self.rows = rows
        self.train_root = train_root
        self.test_root = test_root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        root = self.train_root if row["part"] == "train" else self.test_root
        path = root / row["label"] / row["file"]
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        return self.transform(rgb), CLASS_TO_IDX[row["label"]]


def train_transform() -> Compose:
    return Compose(
        [
            RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
            RandomHorizontalFlip(),
            ToTensor(),
            Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def eval_transform() -> Compose:
    return Compose(
        [
            Resize((IMG_SIZE, IMG_SIZE)),
            ToTensor(),
            Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def describe_transform(transform) -> dict:
    info = {"name": transform.__class__.__name__}
    for attr in (
        "size",
        "scale",
        "ratio",
        "interpolation",
        "antialias",
        "max_size",
        "p",
        "mean",
        "std",
        "inplace",
    ):
        if hasattr(transform, attr):
            info[attr] = json_ready(getattr(transform, attr))
    return info


def make_loader(dataset: Dataset, *, train: bool) -> DataLoader:
    if train:
        return DataLoader(
            dataset,
            batch_size=TRAIN_BATCH,
            shuffle=True,
            drop_last=False,
            num_workers=0,
        )
    return DataLoader(
        dataset,
        batch_size=EVAL_BATCH,
        shuffle=False,
        num_workers=0,
    )


def describe_loader(loader: DataLoader, *, train: bool) -> dict:
    return {
        "train": train,
        "batch_size": loader.batch_size,
        "shuffle": train,
        "drop_last": loader.drop_last,
        "num_workers": loader.num_workers,
        "pin_memory": loader.pin_memory,
        "timeout": loader.timeout,
        "persistent_workers": loader.persistent_workers,
        "prefetch_factor": loader.prefetch_factor,
        "generator": None,
        "sampler": type(loader.sampler).__name__,
        "worker_init_fn": None,
    }


def build_model(regime: str) -> nn.Module:
    """Steps 2–4: weights, a new head, requires_grad. The seed is already set."""
    weights = None if regime == "scratch" else ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    if model.fc.in_features != 512:
        raise RuntimeError(f"Expected fc.in_features=512, got {model.fc.in_features}.")
    model.fc = nn.Linear(512, 6)
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d) and (module.momentum != 0.1 or module.eps != 1e-5):
            raise RuntimeError("BatchNorm left the defaults momentum=0.1, eps=1e-5.")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if regime == "scratch":
        trainable = list(model.parameters())
    elif regime == "frozen":
        trainable = list(model.fc.parameters())
    elif regime == "unfreeze":
        trainable = list(model.layer4.parameters()) + list(model.fc.parameters())
    else:
        raise ValueError(regime)
    for parameter in trainable:
        parameter.requires_grad_(True)
    return model


def make_optimizer(model: nn.Module, regime: str) -> torch.optim.AdamW:
    if regime == "scratch":
        groups = [
            {
                "params": [parameter for parameter in model.parameters() if parameter.requires_grad],
                "lr": LR_HEAD,
                "name": "all",
            }
        ]
    elif regime == "frozen":
        groups = [{"params": list(model.fc.parameters()), "lr": LR_HEAD, "name": "fc"}]
    elif regime == "unfreeze":
        groups = [
            {"params": list(model.fc.parameters()), "lr": LR_HEAD, "name": "fc"},
            {"params": list(model.layer4.parameters()), "lr": LR_LAYER4, "name": "layer4"},
        ]
    else:
        raise ValueError(regime)
    return torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)


def prepare_run(regime: str, seed: int, device: torch.device):
    """Protocol steps 1–5. Each call starts from a fresh seed."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(regime)
    model.to(device=device, dtype=torch.float32)
    optimizer = make_optimizer(model, regime)
    return model, optimizer


def set_train_mode(model: nn.Module, regime: str) -> None:
    """model.train(), then eval() for modules this regime does not train."""
    model.train()
    for name in EVAL_MODULES[regime]:
        getattr(model, name).eval()


def count_parameters(module: nn.Module, *, trainable_only: bool = False) -> int:
    total = 0
    for parameter in module.parameters():
        if trainable_only and not parameter.requires_grad:
            continue
        total += parameter.numel()
    return total


def assert_optimizer_matches_flags(model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
    optimized = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    for parameter in model.parameters():
        in_optimizer = id(parameter) in optimized
        if parameter.requires_grad and not in_optimizer:
            raise RuntimeError("A trainable parameter was not passed to AdamW.")
        if not parameter.requires_grad and in_optimizer:
            raise RuntimeError("A parameter with requires_grad=False was passed to AdamW.")


def describe_optimizer(optimizer: torch.optim.Optimizer) -> dict:
    groups = []
    for group in optimizer.param_groups:
        groups.append(
            {
                "name": group.get("name"),
                "lr": group["lr"],
                "weight_decay": group["weight_decay"],
                "betas": list(group["betas"]),
                "eps": group["eps"],
                "amsgrad": group["amsgrad"],
                "maximize": group["maximize"],
                "foreach": group["foreach"],
                "capturable": group["capturable"],
                "differentiable": group["differentiable"],
                "fused": group["fused"],
                "n_params": sum(parameter.numel() for parameter in group["params"]),
                "n_tensors": len(group["params"]),
            }
        )
    return {"name": "AdamW", "groups": groups}


def snapshot_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def module_changes(model: nn.Module, before: dict[str, torch.Tensor]) -> list[dict]:
    after = model.state_dict()
    rows = []
    for name in TOP_LEVEL:
        module = getattr(model, name)
        params_changed = False
        for parameter_name, _parameter in module.named_parameters():
            key = f"{name}.{parameter_name}"
            if not torch.equal(before[key], after[key].detach().cpu()):
                params_changed = True
                break
        buffer_names = [
            buffer_name
            for buffer_name, _buffer in module.named_buffers()
            if buffer_name.endswith("running_mean") or buffer_name.endswith("running_var")
        ]
        if not buffer_names:
            bn_changed = None
        else:
            bn_changed = False
            for buffer_name in buffer_names:
                key = f"{name}.{buffer_name}"
                if not torch.equal(before[key], after[key].detach().cpu()):
                    bn_changed = True
                    break
        rows.append(
            {
                "module": name,
                "params_changed": params_changed,
                "bn_changed": bn_changed,
                "n_bn_buffers": len(buffer_names),
            }
        )
    return rows


def optimizer_steps(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    regime: str,
    steps: int,
    device: torch.device,
    *,
    use_set_train_mode: bool,
) -> list[float]:
    if use_set_train_mode:
        set_train_mode(model, regime)
    else:
        model.train()
    criterion = nn.CrossEntropyLoss()
    losses = []
    batches = iter(loader)
    for _ in range(steps):
        inputs, targets = next(batches)
        inputs = inputs.to(device=device, dtype=torch.float32)
        targets = targets.to(device)
        optimizer.zero_grad()
        loss = criterion(model(inputs), targets)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return losses


def macro_f1(y_true: np.ndarray, logits: np.ndarray) -> float:
    predicted = logits.argmax(axis=1)
    return float(f1_score(y_true, predicted, average="macro", labels=list(range(len(CLASSES)))))


@torch.no_grad()
def collect_logits(model: nn.Module, loader: DataLoader, device: torch.device):
    """model.eval() and no_grad. Batch order follows the dataset."""
    model.eval()
    logit_chunks = []
    label_chunks = []
    for inputs, targets in loader:
        logits = model(inputs.to(device=device, dtype=torch.float32))
        logit_chunks.append(logits.detach().cpu())
        label_chunks.append(targets)
    return torch.cat(logit_chunks).numpy(), torch.cat(label_chunks).numpy()


def denormalize(images: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, dtype=images.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=images.dtype).view(1, 3, 1, 1)
    return (images * std + mean).clamp(0, 1)


def save_batch_figure(images: torch.Tensor, targets: torch.Tensor, path: Path) -> None:
    shown = denormalize(images[:16].detach().cpu())
    figure, axes = plt.subplots(4, 4, figsize=(10, 10))
    for axis, image, target in zip(axes.ravel(), shown, targets[:16]):
        axis.imshow(image.permute(1, 2, 0).numpy())
        axis.set_title(CLASSES[int(target)], fontsize=10)
        axis.axis("off")
    figure.suptitle(
        "First 16 images of a training batch after augmentation\n"
        "with ImageNet normalization undone (scratch, seed 1)",
        fontsize=12,
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def initial_loss(
    regime: str,
    train_rows: list[dict[str, str]],
    train_root: Path,
    test_root: Path,
    device: torch.device,
) -> float:
    """L0 on the first batch after set_train_mode, before any optimizer step."""
    model, _optimizer = prepare_run(regime, 1, device)
    dataset = SplitImages(
        train_rows, train_root, test_root, train_transform(), allow_test=False
    )
    loader = make_loader(dataset, train=True)
    set_train_mode(model, regime)
    inputs, targets = next(iter(loader))
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        loss = criterion(
            model(inputs.to(device=device, dtype=torch.float32)),
            targets.to(device),
        )
    value = float(loss.item())
    del model
    return value


def parameter_check(regime: str, device: torch.device) -> dict:
    model, optimizer = prepare_run(regime, 1, device)
    assert_optimizer_matches_flags(model, optimizer)
    total = count_parameters(model)
    trainable = count_parameters(model, trainable_only=True)
    described = describe_optimizer(optimizer)
    expected_groups = EXPECTED_GROUPS[regime]
    if total != EXPECTED_PARAMS["total"] or trainable != EXPECTED_PARAMS[regime]:
        raise RuntimeError(
            f"{regime}: parameters {total}/{trainable}, expected "
            f"{EXPECTED_PARAMS['total']}/{EXPECTED_PARAMS[regime]}."
        )
    if len(described["groups"]) != len(expected_groups):
        raise RuntimeError(f"{regime}: unexpected number of AdamW groups.")
    for group, (name, lr, count) in zip(described["groups"], expected_groups):
        if group["name"] != name or group["lr"] != lr or group["n_params"] != count:
            raise RuntimeError(f"{regime}: group {group} does not match {(name, lr, count)}.")
        if group["weight_decay"] != WEIGHT_DECAY:
            raise RuntimeError(f"{regime}: weight_decay {group['weight_decay']}.")
    optimized = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    frozen_in_optimizer = any(
        (not parameter.requires_grad) and id(parameter) in optimized
        for parameter in model.parameters()
    )
    print(
        f"{regime}: parameters {total}, requires_grad=True {trainable}; "
        + ", ".join(
            f"{group['name']} n={group['n_params']} lr={group['lr']}"
            for group in described["groups"]
        )
        + f"; requires_grad=False in the optimizer: {yes_no(frozen_in_optimizer)}"
    )
    del model
    return {
        "regime": regime,
        "total": total,
        "trainable": trainable,
        "groups": described["groups"],
        "frozen_parameter_in_optimizer": frozen_in_optimizer,
    }


def mark_expected(regime: str, rows: list[dict]) -> list[dict]:
    marked = []
    for row in rows:
        expected_params, expected_bn = EXPECTED_UPDATES[regime][row["module"]]
        match = row["params_changed"] is expected_params and row["bn_changed"] is expected_bn
        marked.append({**row, "expected_match": match})
    return marked


def print_update_table(regime: str, rows: list[dict]) -> None:
    print(f"Changes after 5 steps, regime {regime}:")
    print_grid(
        [["module", "parameters", "BN stats", "match"]]
        + [
            [
                row["module"],
                yes_no(row["params_changed"]),
                bn_word(row["bn_changed"]),
                yes_no(row["expected_match"]),
            ]
            for row in rows
        ]
    )


def update_check(
    regime: str,
    train_rows: list[dict[str, str]],
    train_root: Path,
    test_root: Path,
    device: torch.device,
    *,
    use_set_train_mode: bool,
) -> dict:
    model, optimizer = prepare_run(regime, 1, device)
    dataset = SplitImages(
        train_rows, train_root, test_root, train_transform(), allow_test=False
    )
    loader = make_loader(dataset, train=True)
    before = snapshot_state(model)
    losses = optimizer_steps(
        model,
        loader,
        optimizer,
        regime,
        5,
        device,
        use_set_train_mode=use_set_train_mode,
    )
    rows = module_changes(model, before)
    mean_key = "layer1.0.bn1.running_mean"
    var_key = "layer1.0.bn1.running_var"
    after = snapshot_state(model)
    result = {
        "regime": regime,
        "use_set_train_mode": use_set_train_mode,
        "losses": losses,
        "modules": rows,
        "layer1_0_bn1_running_mean_max_abs": float((after[mean_key] - before[mean_key]).abs().max()),
        "layer1_0_bn1_running_var_max_abs": float((after[var_key] - before[var_key]).abs().max()),
    }
    del model
    return result


def train_one(
    regime: str,
    seed: int,
    train_rows: list[dict[str, str]],
    val_rows: list[dict[str, str]],
    train_root: Path,
    test_root: Path,
    device: torch.device,
    split_hash: str,
) -> dict:
    model, optimizer = prepare_run(regime, seed, device)
    train_set = SplitImages(
        train_rows, train_root, test_root, train_transform(), allow_test=False
    )
    val_set = SplitImages(
        val_rows, train_root, test_root, eval_transform(), allow_test=False
    )
    train_loader = make_loader(train_set, train=True)
    val_loader = make_loader(val_set, train=False)
    criterion = nn.CrossEntropyLoss()
    history = []
    started = time.perf_counter()
    val_logits = None
    val_targets = None
    for epoch in range(1, EPOCHS + 1):
        set_train_mode(model, regime)
        weighted_loss = 0.0
        seen = 0
        steps = 0
        last_batch = 0
        for inputs, targets in train_loader:
            inputs = inputs.to(device=device, dtype=torch.float32)
            targets = targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
            batch_size = int(targets.shape[0])
            weighted_loss += float(loss.item()) * batch_size
            seen += batch_size
            steps += 1
            last_batch = batch_size
        if seen != N_TRAIN or steps != STEPS_PER_EPOCH or last_batch != 16:
            raise RuntimeError(
                f"Epoch budget is wrong: seen={seen}, steps={steps}, last_batch={last_batch}."
            )
        train_loss = weighted_loss / N_TRAIN
        val_logits, val_targets = collect_logits(model, val_loader, device)
        score = macro_f1(val_targets, val_logits)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_macro_f1": score})
        print(
            f"[{regime} seed {seed}] epoch {epoch}/{EPOCHS} "
            f"train_loss={train_loss:.4f} val_macro_f1={score:.4f}",
            flush=True,
        )
    elapsed = time.perf_counter() - started
    if val_logits is None or val_targets is None or val_logits.shape != (len(val_rows), len(CLASSES)):
        raise RuntimeError("Unexpected validation logit shape.")
    if not np.array_equal(val_targets, np.array([CLASS_TO_IDX[row["label"]] for row in val_rows])):
        raise RuntimeError("Validation order does not match the split.csv rows.")

    run_dir = ROOT / "runs" / f"{regime}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    np.save(run_dir / "val_logits.npy", val_logits.astype(np.float32))
    state_dict = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(state_dict, run_dir / "weights.pt")
    loss_fn = nn.CrossEntropyLoss()
    record = {
        "regime": regime,
        "seed": seed,
        "val_macro_f1": history[-1]["val_macro_f1"],
        "train_loss_epoch8": history[-1]["train_loss"],
        "train_seconds": elapsed,
        "history": history,
        "split_sha256": split_hash,
        "git": git_metadata(),
        "versions": versions(),
        "device": {
            "type": device.type,
            "name": device_name(device),
        },
        "classes": CLASSES,
        "img_size": IMG_SIZE,
        "transforms": {
            "train": [describe_transform(item) for item in train_transform().transforms],
            "validation_test": [describe_transform(item) for item in eval_transform().transforms],
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
        },
        "model": {
            "architecture": "resnet18",
            "weights": None if regime == "scratch" else "ResNet18_Weights.IMAGENET1K_V1",
            "fc": {"in_features": 512, "out_features": 6, "bias": True, "init": "default"},
            "trainable": {
                "scratch": "all",
                "frozen": "fc",
                "unfreeze": "layer4, fc",
            }[regime],
            "eval_modules_during_train": EVAL_MODULES[regime],
            "total_params": EXPECTED_PARAMS["total"],
            "trainable_params": EXPECTED_PARAMS[regime],
            "bn": {"momentum": 0.1, "eps": 1e-5},
            "dtype": "float32",
        },
        "optimizer": describe_optimizer(optimizer),
        "training": {
            "epochs": EPOCHS,
            "steps_per_epoch": STEPS_PER_EPOCH,
            "optimizer_steps": OPTIMIZER_STEPS,
            "last_batch_size": 16,
            "train_loader": describe_loader(train_loader, train=True),
            "eval_loader": describe_loader(val_loader, train=False),
            "loss": {
                "name": "CrossEntropyLoss",
                "reduction": loss_fn.reduction,
                "label_smoothing": loss_fn.label_smoothing,
                "weight": None,
            },
            "epoch_loss": "sum(Lb * |b|) / 1200",
            "metric": "macro-F1",
            "lr_schedule": None,
            "grad_clip": None,
            "mixed_precision": False,
            "class_weights": None,
            "early_stopping": False,
            "epoch_or_checkpoint_selection": None,
            "train_seconds_includes_validation": True,
        },
    }
    write_json(run_dir / "run.json", record)
    del model
    return record


def run_dir_for(regime: str, seed: int) -> Path:
    return ROOT / "runs" / f"{regime}_seed{seed}"


def load_complete_run(regime: str, seed: int, split_hash: str) -> dict | None:
    """Return a saved run when the log, logits, and weights are complete and the split matches."""
    directory = run_dir_for(regime, seed)
    journal = directory / "run.json"
    logits = directory / "val_logits.npy"
    weights = directory / "weights.pt"
    if not (journal.is_file() and logits.is_file() and weights.is_file()):
        return None
    record = json.loads(journal.read_text(encoding="utf-8"))
    history = record.get("history") or []
    saved_logits = np.load(logits)
    if (
        record.get("regime") != regime
        or int(record.get("seed", -1)) != seed
        or record.get("split_sha256") != split_hash
        or len(history) != EPOCHS
        or history[-1].get("epoch") != EPOCHS
        or saved_logits.shape[1] != len(CLASSES)
    ):
        return None
    print(f"[{regime} seed {seed}] using the saved run, macro-F1={record['val_macro_f1']:.4f}", flush=True)
    return record


def effects_from_records(records: list[dict]) -> dict:
    by_key = {(item["regime"], int(item["seed"])): item for item in records}
    scratch = float(by_key[("scratch", 1)]["val_macro_f1"])
    frozen = [float(by_key[("frozen", seed)]["val_macro_f1"]) for seed in (1, 2, 3)]
    unfreeze = [float(by_key[("unfreeze", seed)]["val_macro_f1"]) for seed in (1, 2, 3)]
    mean_frozen = sum(frozen) / 3
    mean_unfreeze = sum(unfreeze) / 3
    range_frozen = max(frozen) - min(frozen)
    range_unfreeze = max(unfreeze) - min(unfreeze)
    noise = max(range_frozen, range_unfreeze)
    delta_pre = mean_frozen - scratch
    delta_unf = mean_unfreeze - mean_frozen
    means = {"scratch": scratch, "frozen": mean_frozen, "unfreeze": mean_unfreeze}
    best_mean = max(means.values())
    tied = [name for name, value in means.items() if value == best_mean]
    # An exact tie of means is unlikely; on an exact tie the later regime is chosen.
    chosen_regime = max(tied, key=lambda name: ["scratch", "frozen", "unfreeze"].index(name))
    chosen_runs = [by_key[(chosen_regime, seed)] for seed in (1, 2, 3) if (chosen_regime, seed) in by_key]
    chosen = max(chosen_runs, key=lambda item: (float(item["val_macro_f1"]), -int(item["seed"])))
    return {
        "scratch_f1": scratch,
        "frozen_f1": frozen,
        "unfreeze_f1": unfreeze,
        "mean_frozen": mean_frozen,
        "range_frozen": range_frozen,
        "mean_unfreeze": mean_unfreeze,
        "range_unfreeze": range_unfreeze,
        "R": noise,
        "delta_pre": delta_pre,
        "delta_unf": delta_unf,
        "means": means,
        "tied_regimes": tied,
        "chosen_regime": chosen_regime,
        "chosen_seed": int(chosen["seed"]),
        "chosen_f1": float(chosen["val_macro_f1"]),
    }


def verdict(delta: float, noise: float) -> str:
    if abs(delta) <= noise:
        return "the difference is not distinguishable from the spread: no result"
    return "the effect is worth checking, but not proven"


def save_selected_model(regime: str, seed: int) -> None:
    state_dict = torch.load(run_dir_for(regime, seed) / "weights.pt", map_location="cpu", weights_only=True)
    torch.save(
        {
            "state_dict": state_dict,
            "regime": regime,
            "seed": seed,
            "classes": CLASSES,
            "img_size": IMG_SIZE,
        },
        ROOT / "lab3_model.pt",
    )


def save_curves(records: list[dict], path: Path) -> None:
    order = {(regime, seed): position for position, (regime, seed) in enumerate(RUNS)}
    ordered = sorted(records, key=lambda item: order[(item["regime"], int(item["seed"]))])
    colors = ["C0", "C1", "C2", "C3", "C4", "C5", "C6"]
    linestyles = {"scratch": "-", "frozen": "--", "unfreeze": "-."}
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharex=True)
    for record, color in zip(ordered, colors):
        epochs = [row["epoch"] for row in record["history"]]
        label = f"{record['regime']}, s={record['seed']}"
        style = linestyles[record["regime"]]
        axes[0].plot(
            epochs,
            [row["train_loss"] for row in record["history"]],
            color=color,
            linestyle=style,
            marker="o",
            label=label,
        )
        axes[1].plot(
            epochs,
            [row["val_macro_f1"] for row in record["history"]],
            color=color,
            linestyle=style,
            marker="o",
            label=label,
        )
    axes[0].set_title("Train loss")
    axes[1].set_title("macro-F1 on validation")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.set_xticks(range(1, EPOCHS + 1))
        axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("Cross-entropy")
    axes[1].set_ylabel("macro-F1")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12))
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(figure)


def save_confusion_figure(matrix: np.ndarray, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.2, 6.2))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha="right")
    axis.set_yticks(range(len(CLASSES)), CLASSES)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title("Confusion matrix on test")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = int(matrix[row, column])
            axis.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
            )
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def select_errors(rows: list[dict[str, str]], y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray) -> list[dict]:
    groups: dict[tuple[int, int], list[int]] = {}
    for index, (truth, predicted) in enumerate(zip(y_true, y_pred, strict=True)):
        if int(truth) == int(predicted):
            continue
        groups.setdefault((int(truth), int(predicted)), []).append(index)
    for indexes in groups.values():
        indexes.sort(key=lambda index: rows[index]["file"])
    pairs = sorted(groups, key=lambda key: (-len(groups[key]), key[0], key[1]))
    picked = []
    depth = 0
    while len(picked) < 5:
        added = False
        for key in pairs:
            indexes = groups[key]
            if depth >= len(indexes):
                continue
            index = indexes[depth]
            truth, predicted = key
            picked.append(
                {
                    "file": rows[index]["file"],
                    "true_index": truth,
                    "pred_index": predicted,
                    "true": CLASSES[truth],
                    "pred": CLASSES[predicted],
                    "probability": float(probs[index, predicted]),
                    "count": len(indexes),
                    "row_index": index,
                }
            )
            added = True
            if len(picked) == 5:
                break
        if not added:
            break
        depth += 1
    return picked


def save_error_figure(
    picked: list[dict],
    rows: list[dict[str, str]],
    test_root: Path,
    path: Path,
) -> None:
    figure, axes = plt.subplots(1, len(picked), figsize=(3.1 * len(picked), 4.2))
    if len(picked) == 1:
        axes = [axes]
    for axis, item in zip(axes, picked):
        row = rows[item["row_index"]]
        with Image.open(test_root / row["label"] / row["file"]) as image:
            rgb = image.convert("RGB")
        axis.imshow(rgb)
        axis.set_title(
            f"{item['file']}\n{item['true']} → {item['pred']}\n"
            f"p={item['probability']:.3f}, n={item['count']}",
            fontsize=9,
        )
        axis.axis("off")
    figure.suptitle("Five representative errors on test", fontsize=12)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(figure)


def load_run_records() -> list[dict]:
    records = []
    for regime, seed in RUNS:
        path = run_dir_for(regime, seed) / "run.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing log {path}.")
        records.append(json.loads(path.read_text(encoding="utf-8")))
        logits_path = run_dir_for(regime, seed) / "val_logits.npy"
        if not logits_path.is_file():
            raise FileNotFoundError(f"Missing logits {logits_path}.")
    return records


def verify_split_hashes(records: list[dict], split_path: Path) -> str:
    current = split_sha256(split_path)
    mismatches = []
    for record in records:
        recorded = record.get("split_sha256")
        if recorded != current:
            mismatches.append(f"{record['regime']}_seed{record['seed']}={recorded}")
    if mismatches:
        joined = "; ".join(mismatches)
        raise SystemExit(
            "The split.csv hash in the logs does not match the current file "
            f"({current}). {joined}"
        )
    return current


def print_run_table(records: list[dict]) -> None:
    order = {(regime, seed): position for position, (regime, seed) in enumerate(RUNS)}
    ordered = sorted(records, key=lambda item: order[(item["regime"], int(item["seed"]))])
    print_markdown_table(
        ["#", "Regime", "Seed", "Train loss, epoch 8", "macro-F1 validation, epoch 8", "Training time, s"],
        [
            [
                str(index),
                record["regime"],
                str(record["seed"]),
                f"{record['train_loss_epoch8']:.4f}",
                f"{record['val_macro_f1']:.4f}",
                f"{record['train_seconds']:.1f}",
            ]
            for index, record in enumerate(ordered, start=1)
        ],
    )


def print_effects(summary: dict) -> None:
    print("Effect breakdown:")
    print(f"F_scratch,1 = {summary['scratch_f1']:.6f}")
    print(f"F_frozen = {summary['frozen_f1']}")
    print(f"F_unfreeze = {summary['unfreeze_f1']}")
    print(f"mean_frozen = {summary['mean_frozen']:.6f}, R_frozen = {summary['range_frozen']:.6f}")
    print(f"mean_unfreeze = {summary['mean_unfreeze']:.6f}, R_unfreeze = {summary['range_unfreeze']:.6f}")
    print(f"R = {summary['R']:.6f}")
    print(f"delta_pre = {summary['delta_pre']:.6f} → {verdict(summary['delta_pre'], summary['R'])}")
    print(f"delta_unf = {summary['delta_unf']:.6f} → {verdict(summary['delta_unf'], summary['R'])}")
    print(
        f"Selection: {summary['chosen_regime']} seed {summary['chosen_seed']} "
        f"(F = {summary['chosen_f1']:.6f}); regimes tied on the mean: {summary['tied_regimes']}"
    )
    if abs(summary["delta_unf"]) <= summary["R"] and summary["chosen_regime"] in {"frozen", "unfreeze"}:
        print(
            "The choice between frozen and unfreeze was decided by noise: "
            "|delta_unf| is not larger than R. The selection procedure does not change."
        )


def load_selected_model(checkpoint: dict) -> nn.Module:
    model = resnet18(weights=None)
    model.fc = nn.Linear(512, 6)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device="cpu", dtype=torch.float32)
    model.eval()
    return model


def cmd_train(data_root: Path) -> None:
    train_root = resolve_class_root(data_root, "seg_train")
    test_root = resolve_class_root(data_root, "seg_test")
    print(f"seg_train: {train_root}")
    print(f"seg_test: {test_root}")
    rows = build_split(train_root, test_root)
    split_path = ROOT / "split.csv"
    write_split(rows, split_path)
    rows = read_split(split_path)
    report = control_report(split_stats(rows))
    print_control(report)
    if not report["match"]:
        raise SystemExit("The split does not match the control table. Training stopped.")
    split_hash = split_sha256(split_path)
    print(f"SHA-256 split.csv: {split_hash}")

    train_rows = [row for row in rows if row["part"] == "train"]
    val_rows = [row for row in rows if row["part"] == "validation"]
    if len(train_rows) != N_TRAIN or len(val_rows) != EXPECTED_TOTALS["validation"][0]:
        raise RuntimeError("Unexpected train or validation size.")
    device = pick_device()
    print(f"Training device: {device.type} ({device_name(device)})")

    figure_model, _optimizer = prepare_run("scratch", 1, device)
    figure_set = SplitImages(
        train_rows, train_root, test_root, train_transform(), allow_test=False
    )
    figure_loader = make_loader(figure_set, train=True)
    batch_images, batch_targets = next(iter(figure_loader))
    batch_path = ROOT / "figures" / "train_batch.png"
    save_batch_figure(batch_images, batch_targets, batch_path)
    print(f"Batch figure: {batch_path}")
    del figure_model

    ln6 = math.log(6)
    l0 = {
        regime: initial_loss(regime, train_rows, train_root, test_root, device)
        for regime in ("scratch", "frozen")
    }
    print(f"ln 6 = {ln6:.6f}")
    for regime, value in l0.items():
        print(f"L0 {regime} = {value:.6f} (deviation from ln 6: {value - ln6:+.6f})")

    print("Parameter-group check:")
    parameter_reports = [parameter_check(regime, device) for regime in ("scratch", "frozen", "unfreeze")]

    print("Check of what changes over 5 steps:")
    update_reports = []
    for regime in ("frozen", "unfreeze"):
        result = update_check(
            regime, train_rows, train_root, test_root, device, use_set_train_mode=True
        )
        result["modules"] = mark_expected(regime, result["modules"])
        print_update_table(regime, result["modules"])
        if not all(row["expected_match"] for row in result["modules"]):
            raise SystemExit(f"The update check for {regime} did not match the expected result.")
        update_reports.append(result)

    print(BN_BUG_FORECAST)
    buggy = update_check(
        "frozen", train_rows, train_root, test_root, device, use_set_train_mode=False
    )
    print("Intentional model.train() run for frozen, 5 steps:")
    print_grid(
        [["module", "parameters", "BN stats"]]
        + [
            [row["module"], yes_no(row["params_changed"]), bn_word(row["bn_changed"])]
            for row in buggy["modules"]
        ]
    )
    print(
        "max |Δ running_mean| layer1.0.bn1 = "
        f"{buggy['layer1_0_bn1_running_mean_max_abs']:.8e}"
    )
    print(
        "max |Δ running_var| layer1.0.bn1 = "
        f"{buggy['layer1_0_bn1_running_var_max_abs']:.8e}"
    )
    correct = next(item for item in update_reports if item["regime"] == "frozen")
    print(f"Losses of 5 steps with set_train_mode: {correct['losses']}")
    print(f"Losses of 5 steps with model.train(): {buggy['losses']}")

    checks = {
        "split": report,
        "split_sha256": split_hash,
        "disjoint_files": True,
        "batch_figure": str(batch_path.relative_to(ROOT)),
        "ln6": ln6,
        "l0": l0,
        "parameters": parameter_reports,
        "updates": update_reports,
        "bn_bug_forecast": BN_BUG_FORECAST,
        "bn_bug": buggy,
        "device": {"type": device.type, "name": device_name(device)},
        "versions": versions(),
    }
    write_json(ROOT / "checks.json", checks)
    print("Checks matched the expected answers. Starting the seven runs.")

    finished = []
    for regime, seed in RUNS:
        record = load_complete_run(regime, seed, split_hash)
        if record is None:
            record = train_one(
                regime, seed, train_rows, val_rows, train_root, test_root, device, split_hash
            )
        finished.append(record)
    summary = effects_from_records(finished)
    print_effects(summary)
    save_selected_model(summary["chosen_regime"], summary["chosen_seed"])
    print(
        f"Saved lab3_model.pt: {summary['chosen_regime']} seed {summary['chosen_seed']}. "
        "Test was not evaluated in this command."
    )


def cmd_analyze(data_root: Path) -> None:
    split_path = ROOT / "split.csv"
    if not split_path.is_file():
        raise SystemExit("split.csv is missing. Run the train command first.")
    records = load_run_records()
    current_hash = verify_split_hashes(records, split_path)
    print(f"SHA-256 of split.csv matches in all seven logs: {current_hash}")
    commits = {(record["git"]["commit"], record["git"]["dirty"]) for record in records}
    print(f"Log commits (hash, dirty): {sorted(commits, key=lambda item: (item[0] is None, str(item[0])))}")
    for record in records:
        logits = np.load(run_dir_for(record["regime"], int(record["seed"])) / "val_logits.npy")
        rows = read_split(split_path)
        val_rows = [row for row in rows if row["part"] == "validation"]
        if logits.shape != (len(val_rows), len(CLASSES)):
            raise SystemExit(
                f"val_logits shape {logits.shape} is not {(len(val_rows), len(CLASSES))} "
                f"for {record['regime']} seed {record['seed']}."
            )
        recomputed = macro_f1(
            np.array([CLASS_TO_IDX[row["label"]] for row in val_rows]),
            logits,
        )
        if abs(recomputed - float(record["val_macro_f1"])) > 1e-5:
            raise SystemExit(
                f"macro-F1 from val_logits does not match the log for {record['regime']} seed {record['seed']}."
            )
    print_run_table(records)
    curves_path = ROOT / "figures" / "curves.png"
    save_curves(records, curves_path)
    print(f"Curves: {curves_path}")
    summary = effects_from_records(records)
    print_effects(summary)
    times = [float(record["train_seconds"]) for record in records]
    print(
        "Training time of the seven runs, s: "
        f"min {min(times):.1f}, max {max(times):.1f}, "
        f"max/min {max(times) / min(times):.2f}."
    )
    print("The step budget is the same (304).")

    model_path = ROOT / "lab3_model.pt"
    if not model_path.is_file():
        raise SystemExit("lab3_model.pt is missing.")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    if checkpoint.get("regime") != summary["chosen_regime"] or int(checkpoint.get("seed")) != summary["chosen_seed"]:
        raise SystemExit(
            "lab3_model.pt does not match the selection from the logs: "
            f"file {checkpoint.get('regime')} seed {checkpoint.get('seed')}, "
            f"logs {summary['chosen_regime']} seed {summary['chosen_seed']}."
        )
    if list(checkpoint.get("classes")) != CLASSES or int(checkpoint.get("img_size")) != IMG_SIZE:
        raise SystemExit("lab3_model.pt has different classes or img_size.")
    print("lab3_model.pt matches the validation selection rule.")

    train_root = resolve_class_root(data_root, "seg_train")
    test_root = resolve_class_root(data_root, "seg_test")
    rows = read_split(split_path)
    test_rows = [row for row in rows if row["part"] == "test"]
    if len(test_rows) != EXPECTED_TOTALS["test"][0]:
        raise SystemExit(f"split.csv has {len(test_rows)} test rows, expected {EXPECTED_TOTALS['test'][0]}.")
    test_set = SplitImages(
        test_rows, train_root, test_root, eval_transform(), allow_test=True
    )
    test_loader = make_loader(test_set, train=False)
    model = load_selected_model(checkpoint)
    logits, targets = collect_logits(model, test_loader, torch.device("cpu"))
    if not np.array_equal(targets, np.array([CLASS_TO_IDX[row["label"]] for row in test_rows])):
        raise SystemExit("Test order does not match the split.csv rows.")
    predicted = logits.argmax(axis=1)
    score = macro_f1(targets, logits)
    matrix = confusion_matrix(targets, predicted, labels=list(range(len(CLASSES))))
    accuracy = float(np.mean(predicted == targets))
    standard_error = math.sqrt(accuracy * (1.0 - accuracy) / targets.shape[0])
    probabilities = torch.softmax(torch.from_numpy(logits).double(), dim=1).numpy()
    print(f"macro-F1 test = {score:.6f}")
    print(f"accuracy test = {accuracy:.6f}, n = {targets.shape[0]}, SE = {standard_error:.6f}")
    print(
        f"F validation of the selected run = {summary['chosen_f1']:.6f}; "
        f"test − validation = {score - summary['chosen_f1']:+.6f}"
    )
    print("Confusion matrix (rows are the true class, columns are the predicted class):")
    grid = [[""] + list(CLASSES)]
    for label, row in zip(CLASSES, matrix, strict=True):
        grid.append([label] + [str(int(value)) for value in row])
    print_grid(grid)
    confusion_path = ROOT / "figures" / "confusion.png"
    save_confusion_figure(matrix, confusion_path)
    print(f"Confusion figure: {confusion_path}")

    picked = select_errors(test_rows, targets, predicted, probabilities)
    print_markdown_table(
        ["File", "True class", "Predicted class", "Probability", "Count"],
        [
            [
                item["file"],
                item["true"],
                item["pred"],
                f"{item['probability']:.6f}",
                str(item["count"]),
            ]
            for item in picked
        ],
    )
    errors_path = ROOT / "figures" / "errors.png"
    save_error_figure(picked, test_rows, test_root, errors_path)
    print(f"Error figure: {errors_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LR3. ResNet-18 on Intel Image Classification")
    subparsers = parser.add_subparsers(dest="command", required=True)
    train_parser = subparsers.add_parser("train", help="Split, checks, seven runs, and model selection")
    train_parser.add_argument("--data", type=Path, required=True, help="Path to the local dataset copy")
    analyze_parser = subparsers.add_parser("analyze", help="Logs, effects, and a one-time test evaluation on CPU")
    analyze_parser.add_argument("--data", type=Path, required=True, help="Path to the local dataset copy")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data.expanduser().resolve()
    if not data_root.is_dir():
        raise SystemExit(f"Dataset directory not found: {data_root}")
    if args.command == "train":
        cmd_train(data_root)
    elif args.command == "analyze":
        cmd_analyze(data_root)
    else:
        raise SystemExit(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
