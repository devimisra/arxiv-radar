"""Verify the metrics independently of MiniLM, then exercise the complete benchmark."""

from math import log2

import pytest

from evaluate import evaluate, print_results, retrieval_metrics
from utils import DEFAULT_SCORES, load_embedding_model


def test_metrics_use_all_the_relevant_papers_in_the_denominator():
    grades = {"partial": 1, "direct": 2, "missed": 2}
    result = retrieval_metrics(["off-topic", "partial", "direct", "missed"], grades, k=3)
    assert result["MRR"] == 0.5
    assert result["Hit@3"] == 1
    assert result["Precision@3"] == pytest.approx(2 / 3)
    assert result["Recall@3"] == pytest.approx(2 / 3)
    expected = (1 / log2(3) + 3 / log2(4)) / (3 + 3 / log2(3) + 1 / log2(4))
    assert result["NDCG@3"] == pytest.approx(expected)


def test_missing_results_do_not_inflate_precision():
    grades = {"one": 2, "two": 1}
    result = retrieval_metrics(["one"], grades, k=3)
    assert result["Precision@3"] == pytest.approx(1 / 3)
    assert result["Recall@3"] == 0.5
    assert 0 < result["NDCG@3"] < 1
    assert not any(retrieval_metrics([], grades, k=3).values())
    late = retrieval_metrics(["a", "b", "c", "one"], grades, k=3)
    assert late["MRR"] == 0.25
    assert late["Hit@3"] == late["NDCG@3"] == 0


def test_perfect_ranking_and_invalid_inputs():
    assert all(v == 1 for v in retrieval_metrics(["a", "b"], {"a": 2, "b": 1}, 2).values())
    with pytest.raises(ValueError):
        retrieval_metrics(["a", "a"], {"a": 2}, 2)
    with pytest.raises(ValueError):
        retrieval_metrics([], {}, 3)
    with pytest.raises(ValueError):
        retrieval_metrics(["a"], {"a": 1}, 0)


@pytest.mark.model
def test_ranking_benchmark():
    results = evaluate(load_embedding_model())
    print_results(results)
    hybrid = results["Hybrid", None]
    baseline = results["Semantic", None]
    assert hybrid["MRR"] >= 0.60
    assert hybrid["Hit@3"] >= 0.80
    for metric in ("Precision@3", "Recall@3", "NDCG@3"):
        assert hybrid[metric] >= baseline[metric]
    assert (
        results["Hybrid", DEFAULT_SCORES["Hybrid"]]["NDCG@3"]
        >= results["Semantic", DEFAULT_SCORES["Semantic"]]["NDCG@3"]
    )
