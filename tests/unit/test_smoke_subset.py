"""--limit N (Stage 2 smoke) must sample both classes, or AUC is undefined on the subset."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
from tcrp.data.datasets import smoke_subset


def _dataset(labels: list[int]) -> SimpleNamespace:
    return SimpleNamespace(data_frame=pd.DataFrame({"Label": labels}), __len__=lambda: len(labels))


def test_positives_first_file_still_yields_both_classes_in_file_order() -> None:
    # The split CSVs list every pneumothorax before any No Finding row.
    subset = smoke_subset(_dataset([1, 1, 1, 1, 0, 0, 0, 1]), 4)
    assert list(subset.indices) == [0, 4, 1, 5]


def test_a_class_that_runs_out_is_filled_from_the_other() -> None:
    assert list(smoke_subset(_dataset([1, 1, 1, 0]), 3).indices) == [0, 3, 1]


def test_a_limit_beyond_the_dataset_keeps_every_row() -> None:
    assert sorted(smoke_subset(_dataset([0, 1, 0]), 10).indices) == [0, 1, 2]
