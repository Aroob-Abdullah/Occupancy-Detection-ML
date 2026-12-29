"""Train on one week, test on days the models never saw, and save the scores."""
import csv
from pathlib import Path

import numpy as np

from data import SENSORS, change_from_start, load_sequences
from metrics import accuracy, confusion_matrix, macro_f1
from models import DecisionTreeClassifier, RandomForestClassifier, SimpleRNNClassifier

SEEDS = range(5)
LIGHT = SENSORS.index("Light")
OTHERS = [i for i in range(len(SENSORS)) if i != LIGHT]

# Each input set turns the raw sequences into what the models are given.
INPUTS = {
    "all sensors": lambda X: X,
    "no light": lambda X: X[:, :, OTHERS],
    "no light, changes only": lambda X: change_from_start(X[:, :, OTHERS]),
}


def flatten(X):
    return X.reshape(len(X), -1)


def train_tree(X, y, seed):
    model = DecisionTreeClassifier(max_depth=5, min_samples_split=10, seed=seed).fit(flatten(X), y)
    return lambda new: model.predict(flatten(new))


def train_forest(X, y, seed):
    model = RandomForestClassifier(n_estimators=21, max_depth=8, min_samples_split=5, seed=seed)
    model.fit(flatten(X), y)
    return lambda new: model.predict(flatten(new))


def train_rnn(X, y, seed):
    # Scale with the training mean and spread only, so nothing leaks from the test days.
    mean, std = X.mean(axis=(0, 1)), X.std(axis=(0, 1))
    model = SimpleRNNClassifier(input_size=X.shape[2], hidden_size=12, n_classes=2, seed=seed)
    model.fit((X - mean) / std, y, epochs=35, lr=0.02)
    return lambda new: model.predict((new - mean) / std)


def always_empty(X, y, seed):
    return lambda new: np.zeros(len(new), dtype=int)


def one_light_split(X, y, seed):
    """A tree with a single split on the latest light reading."""
    model = DecisionTreeClassifier(max_depth=1).fit(X[:, -1, [LIGHT]], y)
    return lambda new: model.predict(new[:, -1, [LIGHT]])


def experiments():
    yield "baseline", "always empty", always_empty, INPUTS["all sensors"], [0]
    yield "baseline", "one split on light", one_light_split, INPUTS["all sensors"], [0]
    for name, prepare in INPUTS.items():
        yield name, "decision tree", train_tree, prepare, SEEDS
        yield name, "random forest", train_forest, prepare, SEEDS
        yield name, "RNN", train_rnn, prepare, SEEDS


def main():
    X_train, y_train = load_sequences("train")
    tests = {split: load_sequences(split) for split in ("before", "after")}
    rows = []

    print(f"{'inputs':24}{'model':20}{'2-4 Feb':>16}{'11-18 Feb':>16}")
    print(f"{'':44}{'acc     F1':>16}{'acc     F1':>16}")
    for inputs, name, train, prepare, seeds in experiments():
        predictors = [train(prepare(X_train), y_train, seed) for seed in seeds]
        line = f"{inputs:24}{name:20}"
        for split, (X, y) in tests.items():
            matrices = [confusion_matrix(y, predict(prepare(X))) for predict in predictors]
            acc = np.mean([accuracy(m) for m in matrices])
            f1s = [macro_f1(m) for m in matrices]
            rows.append([inputs, name, split, len(predictors), f"{acc:.3f}",
                         f"{np.mean(f1s):.3f}", f"{min(f1s):.3f}", f"{max(f1s):.3f}"])
            line += f"{acc:9.1%}{np.mean(f1s):7.2f}"
        print(line, flush=True)

    out = Path(__file__).resolve().parent / "results.csv"
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["inputs", "model", "test_days", "runs", "accuracy",
                         "macro_f1", "lowest_f1", "highest_f1"])
        writer.writerows(rows)
    print("Saved", out.name)


if __name__ == "__main__":
    main()
