"""The retrieval benchmark's metric functions (benchmarks/metrics.py), checked against hand-computed values."""
import json
import math
from pathlib import Path

import pytest

from benchmarks.metrics import capped_recall, duplicate_rate, mean, ndcg, precision, reciprocal_rank


def test_capped_recall_caps_denominator_at_k():
    assert capped_recall(["a", "x", "b"], {"a", "b", "c", "d", "e"}, k=2) == 0.5      # 1 of min(2, 5)
    assert capped_recall(["a", "a", "x"], {"a", "b"}, k=3) == 0.5                     # repeats count once
    assert capped_recall(["x"], set(), k=3) is None


def test_precision():
    assert precision(["a", "x", "b", "y"], {"a", "b"}, k=4) == 0.5
    assert precision([], {"a"}, k=4) == 0.0
    assert precision(["a"], set(), k=4) is None


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x"], {"a"}) == 0.0
    assert reciprocal_rank(["a"], set()) is None


def test_ndcg_binary_and_repeat_insensitive():
    assert ndcg(["a", "b"], {"a", "b"}, k=10) == pytest.approx(1.0)
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert ndcg(["x", "a"], {"a", "b"}, k=10) == pytest.approx(expected)
    assert ndcg(["a", "a"], {"a"}, k=10) == pytest.approx(1.0)


def test_duplicate_rate():
    same = "Explain the working of a two pass assembler with a neat diagram"
    other = "Define normalization and explain the third normal form in a database"
    assert duplicate_rate([same, same, other]) == 0.5
    assert duplicate_rate([same]) == 0.0
    assert duplicate_rate([]) is None


def test_mean_ignores_missing_values():
    assert mean([1.0, None, 0.0]) == 0.5
    assert mean([None]) is None


def test_dataset_is_well_formed():
    data = json.loads((Path(__file__).parents[1] / "benchmarks" / "retrieval_dataset.json").read_text("utf-8"))
    queries = data["queries"] if isinstance(data, dict) else data
    ids = [q["id"] for q in queries]
    assert len(ids) == len(set(ids)) and len(ids) >= 50
    assert all(q.get("query") and q.get("category") for q in queries)
