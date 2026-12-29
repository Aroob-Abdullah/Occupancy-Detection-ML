"""Load the office sensor readings and cut them into short sequences."""
import csv
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"
SENSORS = ["Temperature", "Humidity", "Light", "CO2"]

# The three files cover different days, so no test day is ever seen in training.
FILES = {
    "train": "datatraining.txt",      # 4-10 February 2015
    "before": "datatest.txt",         # 2-4 February 2015
    "after": "datatest2.txt",         # 11-18 February 2015
}


def load_readings(split):
    """Return one row per minute: sensor values (n, 4) and occupancy (n,)."""
    with open(DATA_DIR / FILES[split], newline="") as f:
        rows = csv.reader(f)
        header = next(rows)
        # Each data row starts with a row number that the header does not name.
        columns = [header.index(name) + 1 for name in SENSORS]
        target = header.index("Occupancy") + 1
        X, y = [], []
        for row in rows:
            X.append([float(row[c]) for c in columns])
            y.append(int(row[target]))
    return np.array(X), np.array(y)


def make_sequences(X, y, steps=6, minutes_apart=5):
    """Pair the last 25 minutes of readings with whether the room is occupied now.

    Returns sequences of shape (samples, steps, sensors) and their labels.
    """
    span = (steps - 1) * minutes_apart
    ends = np.arange(span, len(X), minutes_apart)
    offsets = np.arange(-span, 1, minutes_apart)
    return X[ends[:, None] + offsets], y[ends]


def load_sequences(split):
    return make_sequences(*load_readings(split))


def change_from_start(sequences):
    """Replace each value with its change since the first reading of the sequence."""
    return (sequences - sequences[:, :1])[:, 1:]
