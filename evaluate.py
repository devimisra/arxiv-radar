"""Reproduce the ranking comparison with the same local model and paper pools."""

import argparse
import json
from datetime import datetime, timezone
from math import log2
from pathlib import Path
from statistics import mean

from utils import DEFAULT_SCORES, Paper, load_embedding_model, rank_papers

DATASET = Path(__file__).parent / "benchmarks" / "retrieval.json"


def retrieval_metrics(ranked_ids, grades, k):
    """Treat grades 1 and 2 as hits. Missing result slots count against precision."""
    if k < 1:
        raise ValueError("k must be positive")
    if len(ranked_ids) != len(set(ranked_ids)):
        raise ValueError("Duplicate paper in ranking")
    relevant = sum(grade > 0 for grade in grades.values())
    if not relevant:
        raise ValueError("Each benchmark query needs a relevant paper")

    ranked = [grades.get(key, 0) for key in ranked_ids]
    first = next((i for i, grade in enumerate(ranked, 1) if grade > 0), None)
    hits = sum(grade > 0 for grade in ranked[:k])

    def dcg(values):
        return sum((2**grade - 1) / log2(i + 2) for i, grade in enumerate(values[:k]))

    ideal = dcg(sorted(grades.values(), reverse=True))
    return {
        "MRR": 1 / first if first else 0.0,
        f"Hit@{k}": float(hits > 0),
        f"Precision@{k}": hits / k,
        f"Recall@{k}": hits / relevant,
        f"NDCG@{k}": dcg(ranked) / ideal,
    }


def evaluate(model, k=3, threshold=DEFAULT_SCORES["Hybrid"], *, verbose=False):
    """Run both production rankers, with identical candidates and fixed judgments."""
    groups = json.loads(DATASET.read_text(encoding="utf-8"))
    # Equal dates keep recency out of the comparison. Ties retain the input order.
    date = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = {}
    for group in groups:
        papers = [
            Paper(key, title, abstract, date, date)
            for key, (title, abstract) in group["papers"].items()
        ]
        for query in group["queries"]:
            topics, grades = query["topics"], query["grades"]
            if not grades.keys() <= group["papers"].keys() or not set(grades.values()) <= {1, 2}:
                raise ValueError(f"Invalid grades for {topics}")
            for name in ("Semantic", "Hybrid"):
                matches = rank_papers(papers, topics, -1.0, model, hybrid=name == "Hybrid")
                for cutoff in dict.fromkeys((None, DEFAULT_SCORES["Semantic"], threshold)):
                    ids = [m.paper.arxiv_id for m in matches if cutoff is None or m.score >= cutoff]
                    metrics = retrieval_metrics(ids, grades, k)
                    rows.setdefault((name, cutoff), []).append(metrics)
                    if verbose and cutoff == threshold:
                        print(
                            group["category"],
                            name,
                            f"at {cutoff:.2f}",
                            " · ".join(topics),
                            "->",
                            ", ".join(ids[:k]) or "(none)",
                        )

    print(
        f"{sum(len(g['papers']) for g in groups)} papers, "
        f"{sum(len(g['queries']) for g in groups)} queries"
    )
    averages = {}
    for key, results in rows.items():
        averages[key] = {metric: mean(r[metric] for r in results) for metric in results[0]}
    return averages


def print_results(results):
    labels = next(iter(results.values())).keys()
    print(f"{'Mode':<10} {'Cutoff':>6}" + "".join(f"{label:>14}" for label in labels))
    for (mode, cutoff), values in results.items():
        label = "none" if cutoff is None else f"{cutoff:.2f}"
        print(f"{mode:<10} {label:>6}" + "".join(f"{v:14.3f}" for v in values.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=DEFAULT_SCORES["Hybrid"])
    parser.add_argument("--verbose", action="store_true", help="Show the top results by query")
    args = parser.parse_args()
    if args.k < 1 or not 0 <= args.threshold <= 1:
        parser.error("Use a positive k and a threshold from 0 to 1.")
    print_results(evaluate(load_embedding_model(), args.k, args.threshold, verbose=args.verbose))
