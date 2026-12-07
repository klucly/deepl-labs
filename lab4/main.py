"""Run from the lab4 directory:

    uv run python main.py \
        --model /path/to/lab3_model.pt \
        --split /path/to/split.csv \
        --data /path/to/dataset
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import onnx
import onnx.numpy_helper
import onnxruntime
import PIL
import sklearn
import torch
import torchvision
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)
from PIL import Image
from sklearn.metrics import f1_score
from torch import nn
from torchvision import transforms
from torchvision.models import resnet18

CLASSES = ("buildings", "forest", "glacier", "mountain", "sea", "street")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_SIZE = 160
QUALITY_BATCH = 64
LATENCY_ROUNDS = 3
LATENCY_WARMUP = 20
LATENCY_MEASURES = 100
N_TEST = 1502
N_TRAIN = 1200
N_CALIBRATION = 200

EXPECTED_SPLIT = {
    "train": {"count": N_TRAIN, "name_sum": 11_993_084},
    "test": {"count": N_TEST, "name_sum": 33_351_444},
}
EXPECTED_CALIBRATION = {
    "count": N_CALIBRATION,
    "name_sum": 1_921_470,
    "by_class": {
        "buildings": 40,
        "forest": 35,
        "glacier": 36,
        "mountain": 33,
        "sea": 29,
        "street": 27,
    },
}


def log(message: str) -> None:
    print(message, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LR4: FP32 vs INT8")
    parser.add_argument("--model", type=Path, required=True, help="lab3_model.pt")
    parser.add_argument("--split", type=Path, required=True, help="split.csv from lab3")
    parser.add_argument("--data", type=Path, required=True, help="local copy of Intel Image Classification")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="where to write the onnx files and lab4_results.json",
    )
    return parser.parse_args()


def numeric_stem(filename: str) -> int:
    return int(Path(filename).stem)


def name_sum(rows: list[dict[str, str]]) -> int:
    return sum(numeric_stem(row["file"]) for row in rows)


def read_split(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise SystemExit(f"{path} is empty")
        fields = {name.strip() for name in reader.fieldnames}
        missing = {"file", "label", "part"} - fields
        if missing:
            raise SystemExit(f"{path} is missing columns {sorted(missing)}")
        rows = []
        for raw in reader:
            row = {key.strip(): (value or "").strip() for key, value in raw.items() if key}
            rows.append({"file": row["file"], "label": row["label"], "part": row["part"]})
    if not rows:
        raise SystemExit(f"{path} has no rows")
    return rows


def check_split(rows: list[dict[str, str]]) -> dict[str, dict[str, int]]:
    report = {}
    for part, expected in EXPECTED_SPLIT.items():
        selected = [row for row in rows if row["part"] == part]
        actual = {"count": len(selected), "name_sum": name_sum(selected)}
        report[part] = actual
        if actual != expected:
            raise SystemExit(
                f"Split {part}: expected {expected['count']} / {expected['name_sum']}, "
                f"got {actual['count']} / {actual['name_sum']}"
            )
    seen: dict[str, str] = {}
    for row in rows:
        if row["part"] not in {"train", "validation", "test"}:
            raise SystemExit(f"Unknown part {row['part']!r} for {row['file']}")
        if row["label"] not in CLASSES:
            raise SystemExit(f"Unknown class {row['label']!r} for {row['file']}")
        previous = seen.get(row["file"])
        if previous is not None and previous != row["part"]:
            raise SystemExit(f"{row['file']} is in both {previous} and {row['part']}")
        seen[row["file"]] = row["part"]
    return report


def calibration_subset(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    train_rows = [row for row in rows if row["part"] == "train"]
    ordered = sorted(train_rows, key=lambda row: row["file"])
    if len(ordered) != N_TRAIN:
        raise SystemExit(f"Calibration needs {N_TRAIN} train rows, found {len(ordered)}")
    index = np.random.default_rng(0).permutation(N_TRAIN)[:N_CALIBRATION]
    return [ordered[int(i)] for i in index]


def check_calibration(rows: list[dict[str, str]]) -> dict[str, object]:
    by_class = {name: 0 for name in CLASSES}
    for row in rows:
        by_class[row["label"]] += 1
    actual = {"count": len(rows), "name_sum": name_sum(rows), "by_class": by_class}
    expected = EXPECTED_CALIBRATION
    if actual["count"] != expected["count"] or actual["name_sum"] != expected["name_sum"] or by_class != expected["by_class"]:
        raise SystemExit(
            "Calibration set does not match the control: "
            f"count={actual['count']} sum={actual['name_sum']} by_class={by_class}"
        )
    return actual


def resolve_roots(data_root: Path) -> tuple[Path, Path]:
    """Find the class directories. The official unpack is seg_*/seg_*."""
    candidates = (
        (data_root / "seg_train" / "seg_train", data_root / "seg_test" / "seg_test"),
        (data_root / "seg_train", data_root / "seg_test"),
        (data_root / "data" / "seg_train", data_root / "data" / "seg_test"),
    )
    for train_root, test_root in candidates:
        if (train_root / CLASSES[0]).is_dir() and (test_root / CLASSES[0]).is_dir():
            return train_root, test_root
    raise SystemExit(
        f"{data_root} has neither seg_train/seg_train/<class> nor seg_test/seg_test/<class>"
    )


def image_path(train_root: Path, test_root: Path, row: dict[str, str]) -> Path:
    root = train_root if row["part"] == "train" else test_root
    return root / row["label"] / row["file"]


def make_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def load_images(
    rows: list[dict[str, str]],
    train_root: Path,
    test_root: Path,
    transform: transforms.Compose,
) -> tuple[np.ndarray, np.ndarray]:
    label_to_index = {name: index for index, name in enumerate(CLASSES)}
    images: list[np.ndarray] = []
    labels: list[int] = []
    for row in rows:
        path = image_path(train_root, test_root, row)
        if not path.is_file():
            raise SystemExit(f"Missing image {path}")
        with Image.open(path) as image:
            tensor = transform(image.convert("RGB"))
        images.append(np.ascontiguousarray(tensor.numpy(), dtype=np.float32))
        labels.append(label_to_index[row["label"]])
    stacked = np.stack(images, axis=0)
    return stacked, np.asarray(labels, dtype=np.int64)


def load_model(path: Path) -> tuple[nn.Module, dict[str, object]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = {"state_dict", "regime", "seed", "classes", "img_size"}
    missing = required - set(checkpoint)
    if missing:
        raise SystemExit(f"{path} is missing keys {sorted(missing)}")
    classes = list(checkpoint["classes"])
    if classes != list(CLASSES):
        raise SystemExit(f"Class order {classes} does not match lab3 {list(CLASSES)}")
    img_size = int(checkpoint["img_size"])
    if img_size != IMG_SIZE:
        raise SystemExit(f"img_size={img_size}, the lab4 protocol fixes {IMG_SIZE}")
    model = resnet18(weights=None)
    model.fc = nn.Linear(512, len(CLASSES))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    meta = {
        "regime": checkpoint["regime"],
        "seed": int(checkpoint["seed"]),
        "classes": classes,
        "img_size": img_size,
    }
    return model, meta


def export_fp32(model: nn.Module, img_size: int, path: Path) -> None:
    dummy = torch.zeros(1, 3, img_size, img_size, dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy,),
        str(path),
        dynamo=False,
        opset_version=17,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )


def graph_io(path: Path) -> dict[str, object]:
    model = onnx.load(str(path))
    graph = model.graph
    op_counts: dict[str, int] = {}
    for node in graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
    input_name = graph.input[0].name
    output_name = graph.output[0].name
    batch_dim = graph.input[0].type.tensor_type.shape.dim[0]
    return {
        "input_name": input_name,
        "output_name": output_name,
        "batch_dim_param": batch_dim.dim_param or None,
        "batch_dim_value": int(batch_dim.dim_value) if not batch_dim.dim_param else None,
        "conv": op_counts.get("Conv", 0),
        "batch_normalization": op_counts.get("BatchNormalization", 0),
    }


def make_session(path: Path) -> onnxruntime.InferenceSession:
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(
        str(path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def logits_pytorch(model: nn.Module, images: np.ndarray, batch_size: int) -> np.ndarray:
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, images.shape[0], batch_size):
            batch = torch.from_numpy(images[start : start + batch_size])
            outputs.append(model(batch).numpy())
    return np.concatenate(outputs, axis=0)


def logits_onnx(session: onnxruntime.InferenceSession, images: np.ndarray, batch_size: int) -> np.ndarray:
    input_name = session.get_inputs()[0].name
    output_names = [item.name for item in session.get_outputs()]
    fetch = ["logits"] if "logits" in output_names else None
    outputs: list[np.ndarray] = []
    for start in range(0, images.shape[0], batch_size):
        batch = np.ascontiguousarray(images[start : start + batch_size], dtype=np.float32)
        result = session.run(fetch, {input_name: batch})[0]
        outputs.append(result)
    return np.concatenate(outputs, axis=0)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(
        f1_score(
            y_true,
            y_pred,
            average="macro",
            labels=list(range(len(CLASSES))),
            zero_division=0,
        )
    )


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


def quality_against_fp32(y_true: np.ndarray, y_fp32: np.ndarray, y_variant: np.ndarray) -> dict[str, float | int | bool]:
    fp32_ok = y_fp32 == y_true
    variant_ok = y_variant == y_true
    # b: this variant is correct and FP32 is wrong. c is the opposite.
    b = int(np.count_nonzero(variant_ok & ~fp32_ok))
    c = int(np.count_nonzero(~variant_ok & fp32_ok))
    n = int(y_true.shape[0])
    discordant = b + c
    delta = (b - c) / n
    se = math.sqrt(discordant) / n
    threshold = 2.0 * math.sqrt(discordant)
    return {
        "macro_f1": macro_f1(y_true, y_variant),
        "accuracy": accuracy(y_true, y_variant),
        "agreement_with_fp32": float(np.mean(y_variant == y_fp32)),
        "b": b,
        "c": c,
        "n": n,
        "delta_acc": delta,
        "se_delta_acc": se,
        "noise_threshold": threshold,
        "differs_from_noise": abs(b - c) > threshold,
    }


def single_model_se(accuracy_value: float, n: int) -> float:
    return math.sqrt(accuracy_value * (1.0 - accuracy_value) / n)


def conv_channel_ranges(path: Path) -> dict[str, object]:
    model = onnx.load(str(path))
    initializers = {item.name: onnx.numpy_helper.to_array(item) for item in model.graph.initializer}
    rows = []
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        weight_name = node.input[1]
        if weight_name not in initializers:
            raise SystemExit(f"Weights {weight_name} of node {node.name} are not in initializer")
        weight = initializers[weight_name]
        per_channel = np.max(np.abs(weight), axis=(1, 2, 3))
        median_alpha = float(np.median(per_channel))
        max_alpha = float(np.max(per_channel))
        ratio = max_alpha / median_alpha
        rows.append(
            {
                "name": node.name,
                "weight": weight_name,
                "shape": [int(dim) for dim in weight.shape],
                "r": ratio,
                "max_alpha": max_alpha,
                "median_alpha": median_alpha,
                "bits": math.log2(ratio),
            }
        )
    if len(rows) != 20:
        raise SystemExit(f"Expected 20 convolutions for channel ranges, found {len(rows)}")
    rows.sort(key=lambda row: (-float(row["r"]), str(row["name"])))
    ratios = np.asarray([row["r"] for row in rows], dtype=np.float64)
    median_r = float(np.median(ratios))
    return {
        "n_conv": len(rows),
        "top3": rows[:3],
        "median_r": median_r,
        "median_bits": math.log2(median_r),
        "all": rows,
    }


class ListCalibrationReader(CalibrationDataReader):
    """Yields one calibration tensor at a time, shape 1x3x160x160."""

    def __init__(self, images: np.ndarray, input_name: str) -> None:
        if images.ndim != 4 or images.shape[1:] != (3, IMG_SIZE, IMG_SIZE):
            raise ValueError(f"Expected shape (N, 3, {IMG_SIZE}, {IMG_SIZE}), got {images.shape}")
        self._input_name = input_name
        self._batches = [
            {input_name: np.ascontiguousarray(images[index : index + 1], dtype=np.float32)}
            for index in range(images.shape[0])
        ]
        self._iterator = iter(self._batches)

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iterator, None)

    def rewind(self) -> None:
        self._iterator = iter(self._batches)


def input_name_of(path: Path) -> str:
    model = onnx.load(str(path), load_external_data=False)
    return model.graph.input[0].name


def quantize_model(preprocessed: Path, output: Path, images: np.ndarray, per_channel: bool) -> None:
    reader = ListCalibrationReader(images, input_name_of(preprocessed))
    quantize_static(
        str(preprocessed),
        str(output),
        reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=CalibrationMethod.MinMax,
    )


def file_mb(path: Path) -> float:
    return path.stat().st_size / 1e6


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q, method="linear"))


def measure_latency(
    session_fp32: onnxruntime.InferenceSession,
    session_int8: onnxruntime.InferenceSession,
    image: np.ndarray,
) -> dict[str, dict[str, object]]:
    """Three rounds. Each round runs FP32, then INT8. A sample is only sess.run."""
    if image.shape != (1, 3, IMG_SIZE, IMG_SIZE):
        raise ValueError(f"Latency input must have shape (1, 3, {IMG_SIZE}, {IMG_SIZE})")
    feeds = {
        "fp32": {session_fp32.get_inputs()[0].name: image},
        "int8": {session_int8.get_inputs()[0].name: image},
    }
    sessions = {"fp32": session_fp32, "int8": session_int8}
    per_round: dict[str, list[list[float]]] = {"fp32": [], "int8": []}
    for _ in range(LATENCY_ROUNDS):
        for key in ("fp32", "int8"):
            session = sessions[key]
            feed = feeds[key]
            for _warmup in range(LATENCY_WARMUP):
                session.run(None, feed)
            samples: list[float] = []
            for _measure in range(LATENCY_MEASURES):
                started = time.perf_counter()
                session.run(None, feed)
                samples.append((time.perf_counter() - started) * 1000.0)
            per_round[key].append(samples)

    report: dict[str, dict[str, object]] = {}
    for key, rounds in per_round.items():
        flat = [sample for rnd in rounds for sample in rnd]
        round_p50 = [percentile(rnd, 50) for rnd in rounds]
        round_p95 = [percentile(rnd, 95) for rnd in rounds]
        report[key] = {
            "p50_ms": percentile(flat, 50),
            "p95_ms": percentile(flat, 95),
            "p50_rounds_ms": round_p50,
            "p95_rounds_ms": round_p95,
            "measurements_ms": flat,
            "n_measurements": len(flat),
        }
    return report


def latency_change_measured(fp32_rounds: list[float], int8_rounds: list[float]) -> bool:
    """Closed [min, max] intervals of per-round p50 do not overlap."""
    fp32_low, fp32_high = min(fp32_rounds), max(fp32_rounds)
    int8_low, int8_high = min(int8_rounds), max(int8_rounds)
    separated = fp32_high < int8_low or int8_high < fp32_low
    return separated


def cpu_info() -> dict[str, object]:
    model_name = ""
    flags: set[str] = set()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name") and not model_name:
                model_name = line.split(":", 1)[1].strip()
            elif line.startswith("flags") and not flags:
                flags = set(line.split(":", 1)[1].split())
    os_name = platform.platform()
    os_release = Path("/etc/os-release")
    if os_release.is_file():
        for line in os_release.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("PRETTY_NAME="):
                os_name = line.split("=", 1)[1].strip().strip('"')
                break
    return {
        "model": model_name,
        "os": os_name,
        "avx2": "avx2" in flags,
        "avx512f": "avx512f" in flags,
        "avx512_vnni": "avx512_vnni" in flags,
        "avx_vnni": "avx_vnni" in flags,
    }


def environment() -> dict[str, object]:
    info = cpu_info()
    info.update(
        {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": onnxruntime.__version__,
            "numpy": np.__version__,
            "pillow": PIL.__version__,
            "intra_op_num_threads": 1,
            "inter_op_num_threads": 1,
            "latency_batch_size": 1,
            "quality_batch_size": QUALITY_BATCH,
            "scikit_learn": sklearn.__version__,
        }
    )
    return info


def dump_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def print_quality_table(rows: list[tuple[str, dict[str, object]]]) -> None:
    header = ["variant", "macro-F1", "accuracy", "agreement", "b", "c", "delta_acc ± SE", "noise"]
    body: list[list[str]] = []
    for name, row in rows:
        verdict = "outside noise" if row["differs_from_noise"] else "within noise"
        delta = f"{float(row['delta_acc']):+.4f} ± {float(row['se_delta_acc']):.4f}"
        body.append(
            [
                name,
                fmt(float(row["macro_f1"])),
                fmt(float(row["accuracy"])),
                fmt(float(row["agreement_with_fp32"])),
                str(int(row["b"])),
                str(int(row["c"])),
                delta,
                verdict,
            ]
        )
    widths = [len(cell) for cell in header]
    widths[0] = max(widths[0], len("per-tensor"))
    widths[4] = max(widths[4], 4)
    widths[5] = max(widths[5], 4)
    widths[6] = max(widths[6], len("+0.0000 ± 0.0000"))
    widths[7] = max(widths[7], len("within noise"), len("outside noise"))
    for record in body:
        for index, cell in enumerate(record):
            widths[index] = max(widths[index], len(cell))

    def emit(cells: list[str]) -> None:
        log("  ".join(cell.ljust(widths[index]) for index, cell in enumerate(cells)))

    emit(header)
    for record in body:
        emit(record)


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    onnxruntime.set_default_logger_severity(3)

    log("Loading the model")
    model, model_meta = load_model(args.model)
    rows = read_split(args.split)
    split_report = check_split(rows)
    log(f"Split matches the control: train {split_report['train']}, test {split_report['test']}")

    calibration_rows = calibration_subset(rows)
    calibration_report = check_calibration(calibration_rows)
    log(
        "Calibration: "
        f"{calibration_report['count']} images, name sum {calibration_report['name_sum']}, "
        f"{calibration_report['by_class']}"
    )

    train_root, test_root = resolve_roots(args.data)
    transform = make_transform(IMG_SIZE)
    test_rows = [row for row in rows if row["part"] == "test"]
    if len(test_rows) != N_TEST:
        raise SystemExit(f"Test rows {len(test_rows)}, expected {N_TEST}")

    log(f"Reading {N_TEST} test images")
    test_images, test_labels = load_images(test_rows, train_root, test_root, transform)

    fp32_path = out_dir / "lab4_fp32.onnx"
    log("Exporting lab4_fp32.onnx")
    export_started = time.perf_counter()
    export_fp32(model, IMG_SIZE, fp32_path)
    export_seconds = time.perf_counter() - export_started
    io_report = graph_io(fp32_path)
    if io_report["input_name"] != "input" or io_report["output_name"] != "logits":
        raise SystemExit(f"Input/output names {io_report['input_name']} / {io_report['output_name']}")
    if not io_report["batch_dim_param"]:
        raise SystemExit("Batch axis is not dynamic")
    if io_report["conv"] != 20 or io_report["batch_normalization"] != 0:
        raise SystemExit(
            f"Graph has Conv={io_report['conv']}, BatchNormalization={io_report['batch_normalization']}; "
            "expected 20 and 0"
        )
    log(
        f"Export {export_seconds:.1f} s, Conv={io_report['conv']}, "
        f"BatchNormalization={io_report['batch_normalization']}"
    )

    log("PyTorch and ONNX FP32 logits")
    session_fp32 = make_session(fp32_path)
    pytorch_logits = logits_pytorch(model, test_images, QUALITY_BATCH)
    onnx_logits = logits_onnx(session_fp32, test_images, QUALITY_BATCH)
    max_abs = float(np.max(np.abs(onnx_logits - pytorch_logits)))
    pytorch_pred = pytorch_logits.argmax(axis=1)
    onnx_pred = onnx_logits.argmax(axis=1)
    class_agreement = float(np.mean(pytorch_pred == onnx_pred))
    f1_pytorch = macro_f1(test_labels, pytorch_pred)
    f1_onnx = macro_f1(test_labels, onnx_pred)
    log(f"max |delta logits| = {max_abs:.3e}, class agreement = {class_agreement:.4f}")
    log(f"macro-F1 PyTorch {f1_pytorch:.4f}, ONNX FP32 {f1_onnx:.4f}")
    if max_abs >= 1e-3:
        raise SystemExit(f"Logit difference {max_abs:.3e} is not below 1e-3")
    if class_agreement != 1.0 or f1_pytorch != f1_onnx:
        raise SystemExit("PyTorch and ONNX FP32 classes or macro-F1 differ")

    ranges = conv_channel_ranges(fp32_path)
    top3 = ranges["top3"]
    for row in top3:
        log(f"r={float(row['r']):.4f}  {row['name']}")
    log(f"median r = {float(ranges['median_r']):.4f}, log2(r) = {float(ranges['median_bits']):.4f} bits")

    export_report = {
        "seconds": export_seconds,
        "file_mb": file_mb(fp32_path),
        "max_abs_logit_diff": max_abs,
        "class_agreement": class_agreement,
        "macro_f1_pytorch": f1_pytorch,
        "macro_f1_onnx_fp32": f1_onnx,
        "conv_nodes": io_report["conv"],
        "batch_normalization_nodes": io_report["batch_normalization"],
        "input_name": io_report["input_name"],
        "output_name": io_report["output_name"],
        "batch_dim_param": io_report["batch_dim_param"],
    }

    log("Reading calibration images")
    calibration_images, _labels = load_images(calibration_rows, train_root, test_root, transform)

    prep_path = out_dir / "lab4_fp32_prep.onnx"
    int8_path = out_dir / "lab4_int8.onnx"
    per_tensor_path = out_dir / "lab4_int8_per_tensor.onnx"

    log("quant_pre_process")
    prep_started = time.perf_counter()
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
    preprocess_seconds = time.perf_counter() - prep_started

    log("quantize_static per_channel=True")
    quant_started = time.perf_counter()
    quantize_model(prep_path, int8_path, calibration_images, per_channel=True)
    quant_seconds = time.perf_counter() - quant_started
    log(f"Preprocess {preprocess_seconds:.1f} s, per-channel quantization {quant_seconds:.1f} s")

    log("INT8 quality")
    session_int8 = make_session(int8_path)
    int8_pred = logits_onnx(session_int8, test_images, QUALITY_BATCH).argmax(axis=1)
    # Agreement and the paired counts use ONNX FP32 predictions.
    # Section 1 already checked that those classes match PyTorch.
    fp32_quality = quality_against_fp32(test_labels, onnx_pred, onnx_pred)
    int8_quality = quality_against_fp32(test_labels, onnx_pred, int8_pred)
    se_single = single_model_se(float(fp32_quality["accuracy"]), N_TEST)

    log("quantize_static per_channel=False")
    tensor_started = time.perf_counter()
    quantize_model(prep_path, per_tensor_path, calibration_images, per_channel=False)
    tensor_seconds = time.perf_counter() - tensor_started
    session_tensor = make_session(per_tensor_path)
    tensor_pred = logits_onnx(session_tensor, test_images, QUALITY_BATCH).argmax(axis=1)
    tensor_quality = quality_against_fp32(test_labels, onnx_pred, tensor_pred)
    print_quality_table([("FP32", fp32_quality), ("INT8", int8_quality), ("per-tensor", tensor_quality)])
    log(f"Single-model SE sqrt(p(1-p)/n) = {se_single:.6f}")
    log(f"Per-tensor quantization {tensor_seconds:.1f} s")

    log("Latency: 3 rounds of 20 warmup + 100 measurements, batch 1, 1 thread")
    latency_image = np.ascontiguousarray(test_images[0:1], dtype=np.float32)
    del model, pytorch_logits, calibration_images, test_images
    gc.collect()
    latency = measure_latency(session_fp32, session_int8, latency_image)
    latency["fp32"]["file_mb"] = file_mb(fp32_path)
    latency["int8"]["file_mb"] = file_mb(int8_path)
    fp32_rounds = [float(value) for value in latency["fp32"]["p50_rounds_ms"]]
    int8_rounds = [float(value) for value in latency["int8"]["p50_rounds_ms"]]
    change_measured = latency_change_measured(fp32_rounds, int8_rounds)
    speedup = float(latency["fp32"]["p50_ms"]) / float(latency["int8"]["p50_ms"])
    log(
        f"FP32 {file_mb(fp32_path):.2f} MB  p50 {float(latency['fp32']['p50_ms']):.2f} ms  "
        f"p95 {float(latency['fp32']['p95_ms']):.2f} ms  rounds {fp32_rounds}"
    )
    log(
        f"INT8 {file_mb(int8_path):.2f} MB  p50 {float(latency['int8']['p50_ms']):.2f} ms  "
        f"p95 {float(latency['int8']['p95_ms']):.2f} ms  rounds {int8_rounds}"
    )
    log(f"p50 speedup = {speedup:.3f}, latency change measured = {change_measured}")

    if prep_path.exists():
        prep_path.unlink()

    payload = {
        "model": model_meta,
        "split_check": split_report,
        "calibration": calibration_report,
        "export": export_report,
        "quantization": {
            "preprocess_seconds": preprocess_seconds,
            "per_channel_seconds": quant_seconds,
            "per_tensor_seconds": tensor_seconds,
            "per_channel_file_mb": file_mb(int8_path),
            "per_tensor_file_mb": file_mb(per_tensor_path),
            "quant_format": "QDQ",
            "activation_type": "QUInt8",
            "weight_type": "QInt8",
            "calibrate_method": "MinMax",
            "calibration_batch": 1,
        },
        "quality": {
            "fp32": fp32_quality,
            "int8": int8_quality,
            "int8_per_tensor": tensor_quality,
            "se_single_model": se_single,
        },
        "channel_ranges": ranges,
        "latency": {
            "fp32": latency["fp32"],
            "int8": latency["int8"],
            "speedup_p50": speedup,
            "p95_ratio_fp32_over_int8": float(latency["fp32"]["p95_ms"]) / float(latency["int8"]["p95_ms"]),
            "file_size_ratio_fp32_over_int8": file_mb(fp32_path) / file_mb(int8_path),
            "change_measured": change_measured,
            "rounds": LATENCY_ROUNDS,
            "warmup": LATENCY_WARMUP,
            "measures_per_round": LATENCY_MEASURES,
            "percentile_method": "linear",
        },
        "environment": environment(),
    }
    results_path = out_dir / "lab4_results.json"
    dump_json(results_path, payload)
    log(f"Wrote {results_path}")


if __name__ == "__main__":
    main()
