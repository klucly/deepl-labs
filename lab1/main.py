"""LR1. Manual backpropagation for an MLP on Iris.

Reproduce with:
    uv run python main.py
    uv run python main.py --buggy

PyTorch is only the reference for the comparison. All computation is float64.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from sklearn.datasets import load_iris
from torch import nn

TORCH_ATOL = 1e-12
NUM_ATOL = 1e-7
EPS = 1e-6
TRAIN_PER_CLASS = 35

PARAM_ELEMENTS = (
    ("W1", (0, 0), "W_1[0, 0]"),
    ("b1", (0,), "b_1[0]"),
    ("W2", (0, 0), "W_2[0, 0]"),
    ("b2", (0,), "b_2[0]"),
)

BUG_PREDICTION = """\
Prediction before running the buggy implementation
- The loss on the same parameters will not change: the loss stays mean
  cross-entropy, and only the backward pass changes.
- Nonzero gradients will grow by N = 105. The factor 1/N is removed from
  dL/dZ2, and dL/dW2, dL/db2, dL/dH, dL/dZ1, dL/dW1, and dL/db1 are linear
  in dL/dZ2. Zero entries stay zero.
- The PyTorch comparison should pass for the loss and fail for the gradients:
  the reference still divides by N. The numerical derivative should also
  disagree with backward() where the gradient is nonzero: (L+ - L-) / (2*eps)
  differentiates the unchanged loss.
"""


def load_and_prepare() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified Iris split, 35/15 per class, then standardize from train."""
    features, targets = load_iris(return_X_y=True)
    X = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)

    rng = np.random.default_rng(0)
    train_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    for cls in (0, 1, 2):
        idx = np.flatnonzero(y == cls)
        shuffled = rng.permutation(idx)
        train_parts.append(shuffled[:TRAIN_PER_CLASS])
        test_parts.append(shuffled[TRAIN_PER_CLASS:])

    train_idx = np.concatenate(train_parts)
    test_idx = np.concatenate(test_parts)
    X_train = X[train_idx]
    X_test = X[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0, ddof=0)
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std
    return X_train, y_train, X_test, y_test


def init_parameters() -> dict[str, np.ndarray]:
    """New Generator(0): W1 (He) first, then W2 (Xavier). Biases are zeros."""
    rng = np.random.default_rng(0)
    return {
        "W1": np.asarray(
            rng.normal(loc=0.0, scale=np.sqrt(2.0 / 4.0), size=(4, 8)),
            dtype=np.float64,
        ),
        "b1": np.zeros(8, dtype=np.float64),
        "W2": np.asarray(
            rng.normal(loc=0.0, scale=np.sqrt(2.0 / (8.0 + 3.0)), size=(8, 3)),
            dtype=np.float64,
        ),
        "b2": np.zeros(3, dtype=np.float64),
    }


def stable_log_softmax(logits: np.ndarray) -> np.ndarray:
    """Log-softmax over classes, shifted by the row maximum."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_sum = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    return shifted - log_sum


def mean_cross_entropy(logits: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Cross-entropy averaged over samples. Also returns softmax."""
    log_probs = stable_log_softmax(logits)
    n = y.shape[0]
    loss = -float(np.mean(log_probs[np.arange(n), y]))
    probs = np.exp(log_probs)
    return loss, probs


class TwoLayerNet:
    """X -> Linear(4, 8) -> ReLU -> Linear(8, 3). Gradients are manual.

    average_logit_grad=False drops the division by N only in dL/dZ2.
    The loss itself does not change.
    """

    def __init__(
        self,
        params: dict[str, np.ndarray],
        *,
        average_logit_grad: bool = True,
    ) -> None:
        self.W1 = params["W1"]
        self.b1 = params["b1"]
        self.W2 = params["W2"]
        self.b2 = params["b2"]
        self.average_logit_grad = average_logit_grad
        self.X: np.ndarray | None = None
        self.Z1: np.ndarray | None = None
        self.H: np.ndarray | None = None
        self.Z2: np.ndarray | None = None
        self.y: np.ndarray | None = None
        self.probs: np.ndarray | None = None

    def forward(self, X: np.ndarray, y: np.ndarray) -> float:
        Z1 = X @ self.W1 + self.b1
        H = np.maximum(Z1, 0.0)
        Z2 = H @ self.W2 + self.b2
        loss, probs = mean_cross_entropy(Z2, y)
        self.X = X
        self.Z1 = Z1
        self.H = H
        self.Z2 = Z2
        self.y = y
        self.probs = probs
        return loss

    def backward(self) -> dict[str, np.ndarray]:
        if self.X is None or self.Z1 is None or self.H is None or self.probs is None or self.y is None:
            raise RuntimeError("backward() called before forward()")

        n = self.y.shape[0]
        one_hot = np.zeros_like(self.probs)
        one_hot[np.arange(n), self.y] = 1.0

        # dL/dZ2 for mean cross-entropy: (softmax - one_hot) / N.
        dZ2 = self.probs - one_hot
        if self.average_logit_grad:
            dZ2 = dZ2 / n

        dW2 = self.H.T @ dZ2
        db2 = np.sum(dZ2, axis=0)
        dH = dZ2 @ self.W2.T
        dZ1 = dH * (self.Z1 > 0.0)
        dW1 = self.X.T @ dZ1
        db1 = np.sum(dZ1, axis=0)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def torch_reference(
    X: np.ndarray,
    y: np.ndarray,
    params: dict[str, np.ndarray],
) -> tuple[float, dict[str, np.ndarray]]:
    """Same network. nn.Linear stores weights as (out, in), so copy W.T."""
    torch.set_default_dtype(torch.float64)
    layer1 = nn.Linear(4, 8)
    layer2 = nn.Linear(8, 3)
    with torch.no_grad():
        layer1.weight.copy_(torch.from_numpy(np.ascontiguousarray(params["W1"].T)))
        layer1.bias.copy_(torch.from_numpy(np.ascontiguousarray(params["b1"])))
        layer2.weight.copy_(torch.from_numpy(np.ascontiguousarray(params["W2"].T)))
        layer2.bias.copy_(torch.from_numpy(np.ascontiguousarray(params["b2"])))

    model = nn.Sequential(layer1, nn.ReLU(), layer2)
    inputs = torch.from_numpy(np.ascontiguousarray(X))
    targets = torch.from_numpy(np.ascontiguousarray(y))
    model.zero_grad(set_to_none=True)
    loss = nn.CrossEntropyLoss(reduction="mean")(model(inputs), targets)
    loss.backward()

    grads = {
        "W1": layer1.weight.grad.detach().numpy().T.copy(),
        "b1": layer1.bias.grad.detach().numpy().copy(),
        "W2": layer2.weight.grad.detach().numpy().T.copy(),
        "b2": layer2.bias.grad.detach().numpy().copy(),
    }
    return float(loss.detach()), grads


def max_abs_diff(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.shape != right.shape or not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
        return float("inf")
    return float(np.max(np.abs(left - right)))


def numerical_element(
    net: TwoLayerNet,
    X: np.ndarray,
    y: np.ndarray,
    name: str,
    index: tuple[int, ...],
) -> float:
    """Central difference of one scalar parameter. The value is restored."""
    param = getattr(net, name)
    saved = float(param[index])
    try:
        param[index] = saved + EPS
        loss_plus = net.forward(X, y)
        param[index] = saved - EPS
        loss_minus = net.forward(X, y)
    finally:
        param[index] = saved
    if not np.isfinite(loss_plus) or not np.isfinite(loss_minus):
        return float("inf")
    return (loss_plus - loss_minus) / (2.0 * EPS)


def fmt(value: float) -> str:
    return f"{value:.16e}"


def passed(diff: float, tol: float) -> str:
    return "yes" if np.isfinite(diff) and diff <= tol else "no"


def print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [len(cell) for cell in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def emit(cells: list[str]) -> None:
        padded = [cell.ljust(widths[i]) for i, cell in enumerate(cells)]
        print("| " + " | ".join(padded) + " |")

    emit(headers)
    emit(["-" * width for width in widths])
    for row in rows:
        emit(row)


def class_counts(y: np.ndarray) -> str:
    return ", ".join(f"{cls}: {int(np.sum(y == cls))}" for cls in (0, 1, 2))


def run(average_logit_grad: bool) -> None:
    X_train, y_train, X_test, y_test = load_and_prepare()
    params = init_parameters()
    snapshot = {name: value.copy() for name, value in params.items()}

    print(f"Training set: {X_train.shape[0]} x {X_train.shape[1]}, classes [{class_counts(y_train)}]")
    print(f"Test set: {X_test.shape[0]} x {X_test.shape[1]}, classes [{class_counts(y_test)}]")
    print("Mode:", "correct implementation" if average_logit_grad else "dL/dZ2 is not divided by N")
    print()
    if not average_logit_grad:
        print(BUG_PREDICTION)

    net = TwoLayerNet(params, average_logit_grad=average_logit_grad)
    loss_np = net.forward(X_train, y_train)
    grads = net.backward()

    print("Shapes of the intermediate arrays and gradients:")
    for label, array in (
        ("X", net.X),
        ("Z1", net.Z1),
        ("H", net.H),
        ("Z2", net.Z2),
        ("probs", net.probs),
        ("dW1", grads["W1"]),
        ("db1", grads["b1"]),
        ("dW2", grads["W2"]),
        ("db2", grads["b2"]),
    ):
        print(f"  {label}: {tuple(array.shape)}")
    print()

    loss_torch, grads_torch = torch_reference(X_train, y_train, params)
    loss_diff = abs(loss_np - loss_torch) if np.isfinite(loss_np) and np.isfinite(loss_torch) else float("inf")

    print("Loss")
    print(f"  NumPy:   {fmt(loss_np)}")
    print(f"  PyTorch: {fmt(loss_torch)}")
    print()
    print("PyTorch comparison")
    torch_rows = [["Loss", fmt(loss_diff), passed(loss_diff, TORCH_ATOL)]]
    for name, title in (("W1", "Gradient W_1"), ("b1", "Gradient b_1"), ("W2", "Gradient W_2"), ("b2", "Gradient b_2")):
        diff = max_abs_diff(grads[name], grads_torch[name])
        torch_rows.append([title, fmt(diff), passed(diff, TORCH_ATOL)])
    print_table(
        ["Quantity", "Max absolute difference NumPy / PyTorch", "Check passed"],
        torch_rows,
    )
    print()

    print("Numerical check")
    num_rows: list[list[str]] = []
    for name, index, title in PARAM_ELEMENTS:
        g_manual = float(grads[name][index])
        g_num = numerical_element(net, X_train, y_train, name, index)
        diff = abs(g_manual - g_num) if np.isfinite(g_manual) and np.isfinite(g_num) else float("inf")
        num_rows.append([title, fmt(g_manual), fmt(g_num), fmt(diff), passed(diff, NUM_ATOL)])
    print_table(
        ["Parameter", "backward() gradient", "Numerical derivative", "Absolute difference", "Check passed"],
        num_rows,
    )
    print()

    for name, original in snapshot.items():
        if not np.array_equal(params[name], original):
            raise RuntimeError(f"Parameter {name} changed during the checks")


def main() -> None:
    parser = argparse.ArgumentParser(description="LR1: manual backpropagation and gradient checks.")
    parser.add_argument(
        "--buggy",
        action="store_true",
        help="Drop the division by the number of samples in the logit gradient.",
    )
    args = parser.parse_args()
    run(average_logit_grad=not args.buggy)


if __name__ == "__main__":
    main()
