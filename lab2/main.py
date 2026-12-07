"""LR2. Decision threshold under an asymmetric error cost.

Dependencies are pinned in pyproject.toml and uv.lock. Python 3.12.

    uv sync

Train once, from a local CSV (the file is not in the repository):

    uv run python main.py --data /path/to/creditcard.csv --out results

Analyze the saved predictions, without training and without the CSV:

    uv run python main.py --saved results

Dataset: Credit Card Fraud Detection
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
"""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 0
EPOCHS = 12
BATCH = 1024
LR = 1e-3
HIDDEN = 32
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


@dataclass
class Split:
    x: np.ndarray
    y: np.ndarray
    amount: np.ndarray
    row_ids: np.ndarray


def make_splits(csv: Path) -> tuple[Split, Split, Split, StandardScaler]:
    df = pd.read_csv(csv)
    missing = sorted(set(FEATURES + ["Class"]) - set(df.columns))
    if missing:
        raise ValueError(f"CSV is missing columns: {', '.join(missing)}")
    if not df["Class"].isin([0, 1]).all():
        raise ValueError("Class must contain only labels 0 and 1.")
    y = df["Class"].to_numpy(dtype=np.int64)
    amount = df["Amount"].to_numpy(dtype=np.float64)
    x = df[FEATURES].to_numpy(dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Features contain missing or non-finite values.")
    idx = np.arange(len(y))
    idx_tr, idx_tmp = train_test_split(idx, test_size=0.4, stratify=y, random_state=SEED)
    idx_va, idx_te = train_test_split(
        idx_tmp, test_size=0.5, stratify=y[idx_tmp], random_state=SEED
    )
    scaler = StandardScaler().fit(x[idx_tr])
    tr, va, te = (
        Split(scaler.transform(x[i]).astype(np.float32), y[i], amount[i], i)
        for i in (idx_tr, idx_va, idx_te)
    )
    return tr, va, te, scaler


def train_once(s: Split) -> torch.nn.Module:
    torch.manual_seed(SEED)
    model = torch.nn.Sequential(
        torch.nn.Linear(len(FEATURES), HIDDEN),
        torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN, 1),
    ).to(device="cpu", dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    xt = torch.from_numpy(s.x)
    yt = torch.from_numpy(s.y.astype(np.float32)).unsqueeze(1)
    rng = np.random.default_rng(SEED)
    model.train()
    for epoch in range(EPOCHS):
        order = rng.permutation(len(s.y))
        total = 0.0
        for start in range(0, len(s.y), BATCH):
            batch = torch.from_numpy(order[start : start + BATCH])
            opt.zero_grad()
            loss = loss_fn(model(xt[batch]), yt[batch])
            loss.backward()
            opt.step()
            total += loss.detach().item() * len(batch)
        print(f"  epoch {epoch + 1}/{EPOCHS}  BCE={total / len(s.y):.6f}")
    model.eval()
    return model


@torch.no_grad()
def scores(model: torch.nn.Module, x: np.ndarray) -> np.ndarray:
    model.eval()
    return torch.sigmoid(model(torch.from_numpy(x))).squeeze(1).numpy()


def write_json(path: Path, data: dict[str, object]) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def save_run(
    out: Path,
    model: torch.nn.Module,
    splits: tuple[Split, Split, Split],
    scaler: StandardScaler,
    source: Path,
) -> dict[str, np.ndarray]:
    saved = {}
    for name, split in zip(("train", "validation", "test"), splits, strict=True):
        saved[f"{name}_row_ids"] = split.row_ids
        saved[f"{name}_y"] = split.y
        saved[f"{name}_amount"] = split.amount
        if name != "train":
            saved[f"{name}_scores"] = scores(model, split.x)
    torch.save(model.state_dict(), out / "model.pt")
    np.savez_compressed(out / "predictions.npz", **saved)
    np.savez_compressed(
        out / "preprocessing.npz",
        mean=scaler.mean_,
        scale=scaler.scale_,
        var=scaler.var_,
        n_samples_seen=scaler.n_samples_seen_,
        features=np.asarray(FEATURES),
    )
    write_json(
        out / "run.json",
        {
            "source_csv": str(source.resolve()),
            "features": FEATURES,
            "seed": SEED,
            "epochs": EPOCHS,
            "batch_size": BATCH,
            "learning_rate": LR,
            "architecture": [len(FEATURES), HIDDEN, 1],
            "dtype": "float32",
            "device": "cpu",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": str(torch.__version__),
            "torch_num_threads": torch.get_num_threads(),
        },
    )
    return saved


def load_predictions(directory: Path) -> dict[str, np.ndarray]:
    """Load the saved arrays without training."""
    with np.load(directory / "predictions.npz", allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def split_summary(saved: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for name in ("train", "validation", "test"):
        y = saved[f"{name}_y"]
        positives = int(np.count_nonzero(y == 1))
        rows.append(
            {
                "split": name,
                "n": len(y),
                "positives": positives,
                "positive_fraction": positives / len(y),
            }
        )
    return pd.DataFrame(rows)


COUNT_COLUMNS = ["threshold", "TP", "FP", "FN", "TN", "C"]


def apply_rule(scores: np.ndarray, labels: np.ndarray, threshold: float) -> tuple[int, int, int, int]:
    if np.isposinf(threshold):
        predicted = np.zeros(scores.shape[0], dtype=bool)
    else:
        predicted = scores >= threshold
    actual = labels == 1
    tp = int(np.count_nonzero(predicted & actual))
    fp = int(np.count_nonzero(predicted & ~actual))
    fn = int(np.count_nonzero(~predicted & actual))
    tn = int(np.count_nonzero(~predicted & ~actual))
    return tp, fp, fn, tn


def candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    """Unique scores and +inf, without the cumulative counts."""
    unique = np.unique(scores)
    return np.concatenate([unique, np.array([np.inf], dtype=np.float64)])


def table_direct(scores: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """Direct s >= t scan. Only for sets A, B, and C."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    rows = []
    for threshold in candidate_thresholds(scores):
        tp, fp, fn, tn = apply_rule(scores, labels, float(threshold))
        rows.append((float(threshold), tp, fp, fn, tn, 10 * fn + fp))
    return pd.DataFrame(rows, columns=COUNT_COLUMNS)


def table_cumulative(scores: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    n = int(scores.shape[0])
    total_pos = int(labels.sum())
    total_neg = n - total_pos
    order = np.argsort(-scores, kind="mergesort")
    scores_sorted = scores[order]
    labels_sorted = labels[order]
    group_start = np.empty(n, dtype=bool)
    group_start[0] = True
    group_start[1:] = scores_sorted[1:] != scores_sorted[:-1]
    starts = np.flatnonzero(group_start)
    ends = np.empty(starts.shape[0], dtype=np.int64)
    ends[:-1] = starts[1:] - 1
    ends[-1] = n - 1
    positive_prefix = np.cumsum(labels_sorted, dtype=np.int64)
    included = ends + 1
    tp_group = positive_prefix[ends]
    fp_group = included - tp_group
    fn_group = total_pos - tp_group
    tn_group = total_neg - fp_group
    threshold = np.concatenate([np.array([np.inf], dtype=np.float64), scores_sorted[starts]])
    tp = np.concatenate([np.array([0], dtype=np.int64), tp_group])
    fp = np.concatenate([np.array([0], dtype=np.int64), fp_group])
    fn = np.concatenate([np.array([total_pos], dtype=np.int64), fn_group])
    tn = np.concatenate([np.array([total_neg], dtype=np.int64), tn_group])
    cost = 10 * fn + fp
    return pd.DataFrame(
        {"threshold": threshold, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "C": cost}
    )


def largest_minimizer(table: pd.DataFrame) -> float:
    """Largest threshold among candidates with the minimum cost."""
    best_cost: int | None = None
    best_threshold = 0.0
    for threshold, cost in zip(table["threshold"].to_numpy(), table["C"].to_numpy(), strict=True):
        threshold = float(threshold)
        cost = int(cost)
        if best_cost is None or cost < best_cost or (cost == best_cost and threshold > best_threshold):
            best_cost = cost
            best_threshold = threshold
    return best_threshold


def format_exact(value: float) -> str:
    if np.isposinf(value):
        return "inf"
    return repr(float(value))


def write_candidates(path: Path, table: pd.DataFrame) -> None:
    frame = table.sort_values("threshold", ascending=False, kind="mergesort").reset_index(drop=True)
    frame["threshold"] = [format_exact(float(value)) for value in frame["threshold"].to_numpy()]
    for column in ("TP", "FP", "FN", "TN", "C"):
        frame[column] = frame[column].astype(int)
    frame.to_csv(path, index=False)


def json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, str):
        return value
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if np.isposinf(number):
            return "+inf"
        return number
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is None:
        return None
    return None


def small_check_sets() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Sets A, B, and C.

    In C, eleven 0.5 scores in a row: the first label is 1 and the other ten are 0.
    The sequence also contains 0.8 (label 1) and a final 0.2 (label 0).
    """
    scores_c = np.concatenate([np.array([0.8]), np.full(11, 0.5), np.array([0.2])])
    labels_c = np.concatenate([np.array([1, 1], dtype=np.int64), np.zeros(10, dtype=np.int64), np.array([0])])
    return {
        "A": (
            np.array([0.9, 0.7, 0.7, 0.4, 0.2, 0.1], dtype=np.float64),
            np.array([0, 1, 0, 1, 0, 0], dtype=np.int64),
        ),
        "B": (
            np.array([0.9, 0.6, 0.3], dtype=np.float64),
            np.array([0, 0, 0], dtype=np.int64),
        ),
        "C": (scores_c, labels_c),
    }


def tables_match(direct: pd.DataFrame, fast: pd.DataFrame) -> bool:
    left = direct.sort_values("threshold", ascending=True).reset_index(drop=True)
    right = fast.sort_values("threshold", ascending=True).reset_index(drop=True)
    if len(left) != len(right):
        return False
    if not np.array_equal(left["threshold"].to_numpy(dtype=np.float64), right["threshold"].to_numpy(dtype=np.float64)):
        return False
    for column in ("TP", "FP", "FN", "TN", "C"):
        if not np.array_equal(left[column].to_numpy(dtype=np.int64), right[column].to_numpy(dtype=np.int64)):
            return False
    return True


def verify_search(output_dir: Path) -> tuple[bool, dict[str, object]]:
    """Compare the direct scan and the cumulative sums on A, B, and C."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {}
    passed = True
    for name, (scores, labels) in small_check_sets().items():
        direct = table_direct(scores, labels)
        fast = table_cumulative(scores, labels)
        matched = tables_match(direct, fast)
        chosen_direct = largest_minimizer(direct)
        chosen_fast = largest_minimizer(fast)
        same_choice = bool(
            (np.isposinf(chosen_direct) and np.isposinf(chosen_fast)) or chosen_direct == chosen_fast
        )
        ok = matched and same_choice
        passed = passed and ok
        write_candidates(output_dir / f"{name}_direct.csv", direct)
        write_candidates(output_dir / f"{name}_cumulative.csv", fast)
        report[name] = {
            "match": ok,
            "tables_equal": matched,
            "same_threshold": same_choice,
            "threshold_direct": chosen_direct,
            "threshold_cumulative": chosen_fast,
        }
        print(f"\nSet {name}: match={'yes' if ok else 'NO'}, t*={format_exact(chosen_direct)}")
        view = direct.copy()
        view["threshold"] = view["threshold"].map(lambda value: format_exact(float(value)))
        print(view.to_string(index=False))
    report["passed"] = passed
    write_json(output_dir / "summary.json", json_safe(report))
    return passed, report


def rates(tp: int, fp: int, fn: int, tn: int) -> dict[str, object]:
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "C": 10 * fn + fp,
        "precision": (tp / (tp + fp)) if (tp + fp) else None,
        "recall": (tp / (tp + fn)) if (tp + fn) else None,
        "fpr": (fp / (fp + tn)) if (fp + tn) else None,
    }


def rule_record(name: str, threshold: float, tp: int, fp: int, fn: int, tn: int) -> dict[str, object]:
    record = {"rule": name, "threshold": threshold if np.isfinite(threshold) else "+inf"}
    record.update(rates(tp, fp, fn, tn))
    return record


def plot_validation_curves(
    labels: np.ndarray,
    scores: np.ndarray,
    marked: list[tuple[str, float, int, int, int, int]],
    output_dir: Path,
) -> float:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    roc_auc = float(roc_auc_score(labels, scores))
    precision, recall, _ = precision_recall_curve(labels, scores)
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    prevalence = float(labels.mean())

    figure, axis = plt.subplots(figsize=(7, 5))
    axis.plot(recall, precision, color="#1f4e79", linewidth=1.5, label="PR")
    axis.axhline(prevalence, color="#888888", linestyle="--", linewidth=1, label=f"fraud share = {prevalence:.4f}")
    for name, _threshold, tp, fp, fn, _tn in marked:
        if tp + fp == 0 or tp + fn == 0:
            continue
        axis.scatter([tp / (tp + fn)], [tp / (tp + fp)], s=36, zorder=3, label=name)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.05)
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Precision-recall curve, validation")
    axis.grid(True, linewidth=0.4, alpha=0.6)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "validation_pr_curve.png", dpi=140)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 5))
    axis.plot(fpr, tpr, color="#1f4e79", linewidth=1.5, label=f"ROC, AUC = {roc_auc:.4f}")
    axis.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1, label="random classifier")
    for name, _threshold, tp, fp, fn, tn in marked:
        if tp + fn == 0 or fp + tn == 0:
            continue
        axis.scatter([fp / (fp + tn)], [tp / (tp + fn)], s=36, zorder=3, label=name)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.05)
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("ROC curve, validation")
    axis.grid(True, linewidth=0.4, alpha=0.6)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "validation_roc_curve.png", dpi=140)
    plt.close(figure)
    return roc_auc


def error_summary(amount: np.ndarray, scores: np.ndarray, threshold: float, mask: np.ndarray) -> dict[str, object]:
    indexes = np.flatnonzero(mask)
    summary: dict[str, object] = {"n": int(indexes.size)}
    if indexes.size == 0 or np.isposinf(threshold):
        return summary
    amounts = amount[indexes]
    distance = scores[indexes] - float(threshold)
    summary.update(
        {
            "amount_min": float(amounts.min()),
            "amount_median": float(np.median(amounts)),
            "amount_mean": float(amounts.mean()),
            "amount_max": float(amounts.max()),
            "score_minus_t_min": float(distance.min()),
            "score_minus_t_median": float(np.median(distance)),
            "score_minus_t_mean": float(distance.mean()),
            "score_minus_t_max": float(distance.max()),
        }
    )
    return summary


def error_examples(
    row_ids: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    amount: np.ndarray,
    threshold: float,
    limit: int = 5,
) -> tuple[pd.DataFrame, dict[str, object]]:
    actual = labels == 1
    if np.isposinf(threshold):
        predicted = np.zeros(labels.shape[0], dtype=bool)
    else:
        predicted = scores >= threshold
    masks = {"FP": predicted & ~actual, "FN": ~predicted & actual}
    records = []
    for kind, mask in masks.items():
        indexes = np.flatnonzero(mask)
        indexes = indexes[np.argsort(row_ids[indexes], kind="mergesort")][:limit]
        for index in indexes:
            records.append(
                {
                    "csv_row": int(row_ids[index]),
                    "error": kind,
                    "label": int(labels[index]),
                    "score": float(scores[index]),
                    "amount": float(amount[index]),
                }
            )
    frame = pd.DataFrame(records, columns=["csv_row", "error", "label", "score", "amount"])
    aggregates = {
        "FP": error_summary(amount, scores, threshold, masks["FP"]),
        "FN": error_summary(amount, scores, threshold, masks["FN"]),
        "test_fraud_amount_median": float(np.median(amount[actual])) if actual.any() else None,
        "test_legit_amount_median": float(np.median(amount[~actual])) if (~actual).any() else None,
    }
    return frame, aggregates


def print_rules(title: str, rules: list[dict[str, object]]) -> None:
    frame = pd.DataFrame(rules)
    if "threshold" in frame.columns:
        frame["threshold"] = [
            value if isinstance(value, str) else format_exact(float(value)) for value in frame["threshold"]
        ]
    print(f"\n{title}")
    print(frame.to_string(index=False))


def analyze(directory: Path) -> None:
    directory = directory.resolve()
    archive = directory / "predictions.npz"
    if not archive.is_file():
        raise FileNotFoundError(f"Missing {archive}. Train first with --data and --out.")
    saved = load_predictions(directory)
    summary = split_summary(saved)
    summary.to_csv(directory / "split_summary.csv", index=False)
    print(summary.to_string(index=False))

    print("\nThreshold-search check (direct counts against cumulative sums)")
    passed, checks = verify_search(directory / "checks")
    if not passed:
        raise SystemExit("Threshold-search check failed. Test evaluation was stopped.")

    val_labels = np.asarray(saved["validation_y"], dtype=np.int64)
    val_scores = np.asarray(saved["validation_scores"], dtype=np.float64)
    candidates = table_cumulative(val_scores, val_labels)
    write_candidates(directory / "validation_candidates.csv", candidates)
    t_star = largest_minimizer(candidates)
    (directory / "t_star.txt").write_text(format_exact(t_star) + "\n", encoding="utf-8")

    validation_rules = []
    marked = []
    for name, threshold in (("t = 0.5", 0.5), ("t*", t_star), ("+inf", float(np.inf))):
        tp, fp, fn, tn = apply_rule(val_scores, val_labels, threshold)
        validation_rules.append(rule_record(name, threshold, tp, fp, fn, tn))
        marked.append((name, threshold, tp, fp, fn, tn))
    rules_frame = pd.DataFrame(
        [
            {
                "rule": rule["rule"],
                "threshold": format_exact(np.inf if rule["threshold"] == "+inf" else float(rule["threshold"])),
                "TP": rule["TP"],
                "FP": rule["FP"],
                "FN": rule["FN"],
                "TN": rule["TN"],
                "C": rule["C"],
            }
            for rule in validation_rules
        ]
    )
    rules_frame.to_csv(directory / "validation_thresholds.csv", index=False)
    print_rules("Validation", validation_rules)

    roc_auc = plot_validation_curves(val_labels, val_scores, marked, directory)
    print(f"\nROC-AUC (validation) = {roc_auc:.6f}")
    print(f"t* = {format_exact(t_star)}")

    test_labels = np.asarray(saved["test_y"], dtype=np.int64)
    test_scores = np.asarray(saved["test_scores"], dtype=np.float64)
    test_amount = np.asarray(saved["test_amount"], dtype=np.float64)
    test_rows = np.asarray(saved["test_row_ids"])
    test_rules = []
    for name, threshold in (("t*", t_star), ("t = 0.5 (not used to choose)", 0.5)):
        tp, fp, fn, tn = apply_rule(test_scores, test_labels, threshold)
        test_rules.append(rule_record(name, threshold, tp, fp, fn, tn))
    print_rules("Test (threshold fixed on validation)", test_rules)

    examples, aggregates = error_examples(test_rows, test_labels, test_scores, test_amount, t_star)
    examples.to_csv(directory / "error_examples.csv", index=False)
    print("\nFirst test errors by CSV row number")
    print(examples.to_string(index=False))

    payload = {
        "checks_passed": True,
        "checks": checks,
        "roc_auc_validation": roc_auc,
        "t_star": t_star,
        "validation_rules": validation_rules,
        "test_rules": test_rules,
        "test_threshold_note": "Threshold t* was chosen on validation only. The test row at 0.5 is not used to change the threshold.",
        "error_examples": examples.to_dict(orient="records"),
        "error_aggregates": aggregates,
        "split": summary.to_dict(orient="records"),
    }
    write_json(directory / "analysis.json", json_safe(payload))
    print(f"\nAnalysis written to: {directory}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--data", type=Path, help="Path to creditcard.csv for the one training run")
    mode.add_argument("--saved", type=Path, help="Directory of saved predictions: analysis without training")
    parser.add_argument("--out", type=Path, help="Directory for the training outputs")
    args = parser.parse_args()
    if args.saved is not None:
        if args.out is not None:
            parser.error("In --saved mode, --out is not used.")
        analyze(args.saved)
        return
    if args.out is None:
        parser.error("Pass --out for training.")
    out = args.out
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(
            "The --out directory is not empty, or the path is a file. "
            "Use the saved predictions for analysis."
        )
    train, validation, test, scaler = make_splits(args.data)
    out.mkdir(parents=True, exist_ok=True)
    model = train_once(train)
    saved = save_run(out, model, (train, validation, test), scaler, args.data)
    summary = split_summary(saved)
    summary.to_csv(out / "split_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Weights and predictions written to: {out.resolve()}")


if __name__ == "__main__":
    main()
