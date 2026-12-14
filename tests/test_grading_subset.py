"""GradingDataset slide-subset knob (learning-curve probe, REPORT.md §13.6)."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ml.data.datasets.grading import GradingDataset


tmp = Path(tempfile.mkdtemp())
emb = tmp / "embeddings"
emb.mkdir()

# 24 training slides spanning all four Nottingham classes.
grades = [0] * 12 + [1] * 6 + [2] * 4 + [3] * 2
slide_ids = [f"2020_{i:05}-01-T" for i in range(len(grades))]
for slide in slide_ids:
    pd.DataFrame(
        {
            "x": range(3),
            "y": range(3),
            "embedding": [np.full(4, i, dtype="float32") for i in range(3)],
        }
    ).to_parquet(emb / f"{slide}.parquet")
labels_csv = tmp / "labels.csv"
pd.DataFrame(
    {"slide_id": slide_ids, "grade": grades, "split": ["train"] * len(grades)}
).to_csv(labels_csv, index=False)

N = len(slide_ids)

# Default is a no-op: every slide served, grades aligned with __getitem__ order.
full = GradingDataset(emb, labels_csv, "train")
assert len(full) == N
assert full.grades.tolist() == grades
assert [full[i][2]["slide_id"] for i in range(N)] == slide_ids

# 50 % keeps half the slides, drawn without replacement.
half = GradingDataset(emb, labels_csv, "train", subset_fraction=0.5)
assert len(half) == N // 2
half_ids = [half[i][2]["slide_id"] for i in range(len(half))]
assert len(set(half_ids)) == len(half_ids), "subset must not repeat slides"
assert set(half_ids) <= set(slide_ids)
# grades stay aligned with the served slides
assert half.grades.tolist() == [grades[slide_ids.index(s)] for s in half_ids]

# Reproducible: the same seed replays the same subset.
again = GradingDataset(emb, labels_csv, "train", subset_fraction=0.5, subset_seed=0)
assert [again[i][2]["slide_id"] for i in range(len(again))] == half_ids

# A different seed draws a different subset (24-choose-12 collisions ~1/2.7M).
other = GradingDataset(emb, labels_csv, "train", subset_fraction=0.5, subset_seed=7)
other_ids = [other[i][2]["slide_id"] for i in range(len(other))]
assert other_ids != half_ids, "different subset_seed must change the draw"

# fraction=1.0 is a no-op regardless of the seed.
whole = GradingDataset(emb, labels_csv, "train", subset_fraction=1.0, subset_seed=99)
assert len(whole) == N and [whole[i][2]["slide_id"] for i in range(N)] == slide_ids

# Out-of-range fractions are rejected at the boundary.
for bad in (0.0, -0.1, 1.5):
    try:
        GradingDataset(emb, labels_csv, "train", subset_fraction=bad)
    except ValueError:
        pass
    else:
        raise AssertionError(f"subset_fraction={bad} must raise ValueError")

print("GradingDataset slide-subset test passed")
