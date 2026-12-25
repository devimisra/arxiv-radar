"""Ranking and metadata tests. Only the model evaluation needs model weights."""

from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import arxiv
import numpy as np
import pytest

import utils
from terminology import candidate_terms
from utils import (
    Paper,
    Scan,
    fetch_arxiv_papers,
    generate_markdown_report,
    parse_topics,
    rank_papers,
)

NOW = datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc)


def paper(text, number=1, age=0):
    return Paper(
        f"2603.{number:05}v2", "A study of pulsar timing", text, NOW - timedelta(days=age), NOW
    )


def test_fetch_uses_submission_window_and_all_pages(monkeypatch):
    def result(number, days):
        return arxiv.Result(
            entry_id=f"http://arxiv.org/abs/2603.{number:05}v2",
            title="A  paper",
            summary="A\nnew result.",
            published=NOW - timedelta(days=days),
            updated=NOW,
        )

    records = [result(n, 2) for n in range(260)]
    records.extend([result(1, 2), result(999, 30)])
    results = Mock(return_value=iter(records))
    monkeypatch.setattr(utils._client, "results", results)
    papers = fetch_arxiv_papers("cs.LG", (NOW - timedelta(days=7)).date(), NOW.date())
    search = results.call_args.args[0]
    assert search.query == "cat:cs.LG AND submittedDate:[202603030000 TO 202603102359]"
    assert search.sort_by == arxiv.SortCriterion.SubmittedDate
    assert search.max_results is None
    assert len(papers) == 260
    assert papers[-1].url == "https://arxiv.org/abs/2603.00259v2"
    assert papers[-1].summary == "A new result."
    assert papers[-1].published == NOW - timedelta(days=2)


def test_topics_and_inputs():
    assert parse_topics(" LoRA, ,lora\n  jet   breaks, , ") == ("LoRA", "jet breaks")
    assert parse_topics(" , \n, ") == ()
    for code in ("cs.LG", "astro-ph.HE", "quant-ph", "cond-mat.mtrl-sci"):
        assert utils.valid_category(code)
    with pytest.raises(ValueError):
        fetch_arxiv_papers("cs.LG OR all:everything", NOW.date(), NOW.date())


def test_keyword_ranking_excerpts_threshold_and_tie_breaks():
    papers = [
        paper("A gamma-ray flare.", 1),
        paper("Here is a pulsar. Gamma-ray bursts recur at 2.5 GHz.", 2, 1),
        paper("A gamma ray burst.", 3, 2),
        paper("The star is young. We detect gamma ray bursts.", 4),
        paper("Ancient pottery.", 5),
    ]
    topics = ("pulsar timing", "gamma ray bursts")
    matches = rank_papers(papers, topics, 0.5)
    assert [m.paper for m in matches] == [papers[3], papers[1], papers[0], papers[2]]
    assert matches[1].topic == topics[1]
    assert matches[1].excerpt == "Gamma-ray bursts recur at 2.5 GHz."
    assert matches[1].score == 1
    assert matches[2].score == pytest.approx(2 / 3)
    assert len(rank_papers(papers, topics, 0.75)) == 2
    assert rank_papers([papers[-1]], topics, 0.0) == []
    assert rank_papers([], topics, 0.5) == []
    assert rank_papers(papers, (), 0.5) == []


def test_semantic_topics_encoded_once_and_excerpts_from_matches_only():
    texts = {
        "jets": [1.0, 0.0],
        "stars": [0.0, 1.0],
        "First. Second.": [0.6, 0.8],
        "First.": [1.0, 0.0],
        "Second.": [0.0, 1.0],
        "Single.": [1.0, 0.0],
        "Noise. Unrelated.": [0.0, 0.0],
    }
    model = Mock()
    model.encode.side_effect = lambda items, **kwargs: np.array([texts[t] for t in items])
    papers = [paper("First. Second."), paper("Single.", 2), paper("Noise. Unrelated.", 3)]
    matches = rank_papers(papers, ("jets", "stars"), 0.8, model, hybrid=False)
    assert [(m.topic, m.excerpt) for m in matches] == [("jets", "Single."), ("stars", "Second.")]
    batches = [call.args[0] for call in model.encode.call_args_list]
    assert batches == [["jets", "stars"], [p.summary for p in papers], ["First.", "Second."]]
    assert all(call.kwargs["normalize_embeddings"] for call in model.encode.call_args_list)


def test_excerpts_preserve_scientific_abbreviations_and_keywords():
    abstract = "See Fig. 2 for the fit. Pulsar timing reveals a delay of 1.5 ms."
    (match,) = rank_papers([paper(abstract)], ("pulsar timing",), 1.0)
    assert match.excerpt == "Pulsar timing reveals a delay of 1.5 ms."
    assert match.excerpt in abstract
    assert "pulsar timing" in [s.casefold() for s in match.keywords]
    assert 1 <= len(match.keywords) <= 3
    assert utils._sentences(abstract)[0] == "See Fig. 2 for the fit."


def test_report_preserves_scan_time_and_actual_submission_date():
    topics = ("pulsar", "black holes")
    matches = rank_papers([paper("Stars rotate. We study a pulsar.", age=2)], topics, 0.5)
    report = generate_markdown_report(
        Scan("astro-ph.HE", topics, 7, 0.5, NOW, "Keyword", 1, matches)
    )
    assert "2026-03-10 12:00 UTC" in report
    assert "**Submitted** 2026-03-08" in report
    assert "**Updated** 2026-03-10" in report
    assert "> We study a pulsar." in report
    assert "https://arxiv.org/abs/2603.00001v2" in report
    assert "pulsar, black holes" in report
    assert "Keyword" in report


@pytest.mark.model
def test_retrieval_mrr_and_hit_rate():
    model = utils.load_embedding_model()
    papers = [
        paper(
            "We present a new method for 4-bit quantization using double quantization to reduce memory footprint.",
            1,
        ),
        paper(
            "This paper explores reinforcement learning from human feedback (RLHF) to align language models.",
            2,
        ),
        paper(
            "Our research maps the gaseous envelope of a hot Jupiter during transit to detect water vapor signatures.",
            3,
        ),
        paper(
            "Analyzing the maximum a posteriori log-likelihood of spider pulsar kinematics in the Milky Way.",
            4,
        ),
    ]
    queries = [
        "model quantization techniques",
        "LLM alignment and RLHF",
        "exoplanet atmospheric characterization",
        "pulsar kinematics",
    ]
    reciprocal_ranks = []
    for query, expected in zip(queries, papers):
        matches = rank_papers(papers, (query,), 0, model, hybrid=False)
        rank = [m.paper for m in matches].index(expected) + 1
        assert rank <= 3
        reciprocal_ranks.append(1 / rank)
    assert np.mean(reciprocal_ranks) >= 0.60

    recent = paper("We present observations. JWST detected a supernova in late-time spectroscopy.")
    (match,) = rank_papers([recent], ("supernova detection with JWST",), 0.3, model)
    assert match.excerpt == "JWST detected a supernova in late-time spectroscopy."


def test_model_loading_never_uses_saved_credentials(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    download = Mock(side_effect=lambda repo, name, **kwargs: str(tmp_path / name))
    constructor = Mock()
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=constructor)
    )
    utils.load_embedding_model()
    assert download.call_count == len(utils.MODEL_FILES)
    for call in download.call_args_list:
        assert call.kwargs["token"] is False
        assert call.kwargs["revision"] == utils.MODEL_REVISION
    constructor.assert_called_once_with(
        str(tmp_path), device="cpu", local_files_only=True, token=False
    )


def test_hybrid_combines_fields_before_choosing_the_topic():
    # The title favors "jets" but the abstract favors "stars". The two
    # perfect scores belong to different topics and cannot be added together.
    vectors = {
        "jets": [1.0, 0.0],
        "stars": [0.0, 1.0],
        "Jet": [1.0, 0.0],
        "Jet physics. Stars dominate.": [0.0, 1.0],
        "Jet physics.": [1.0, 0.0],
        "Stars dominate.": [0.0, 1.0],
    }
    model = Mock()
    model.encode.side_effect = lambda items, **kwargs: np.array([vectors[t] for t in items])
    record = Paper("one", "Jet", "Jet physics. Stars dominate.", NOW, NOW)
    (match,) = rank_papers([record], ("jets", "stars"), 0.6, model)
    assert match.topic == "jets"
    assert match.score == pytest.approx(0.6)
    assert match.excerpt == "Jet physics."
    assert match.breakdown == utils.HybridScore(1.0, 0.0, 1.0)
    assert [c.args[0] for c in model.encode.call_args_list] == [
        ["jets", "stars"],
        [record.summary],
        [record.title],
        ["Jet physics.", "Stars dominate."],
    ]
    assert not rank_papers([record], ("jets", "stars"), 0.61, model)


def test_hybrid_can_find_paraphrases_and_boost_a_stronger_title():
    model = Mock()
    model.encode.side_effect = lambda items, **kwargs: np.array([[1.0, 0.0]] * len(items))
    broad = Paper("a", "Energetic explosions", "An expanding shell of debris.", NOW, NOW)
    direct = Paper("b", "A supernova remnant", broad.summary, NOW - timedelta(days=1), NOW)
    matches = rank_papers([broad, direct], ("supernova remnants",), 0.45, model)
    assert [m.paper for m in matches] == [direct, broad]
    assert [m.score for m in matches] == pytest.approx([0.9, 0.8])
    assert [m.breakdown.coverage for m in matches] == [0.5, 0.0]


def test_hybrid_distinct_words_and_missing_title():
    coverage = utils._word_coverage(
        ["Gamma-ray burst"], ["Gamma rays and gamma rays."], ["the gamma ray bursts", "galaxy"]
    )
    np.testing.assert_allclose(coverage, [[(1 + 2 / 3) / 2, 0]])
    model = Mock()
    model.encode.side_effect = lambda items, **kwargs: np.array([[1.0, 0.0]] * len(items))
    record = Paper("missing", "0", "We observe a pulsar.", NOW, NOW)
    (match,) = rank_papers([record], ("pulsar",), 1.0, model)
    assert match.score == 1
    assert match.breakdown.coverage == 1


def test_comparison_ranks_before_excluding_and_reuses_embeddings():
    # The strongest abstract also matches Hybrid. The next ten tie on
    # Semantic score, so only the newest nine fit on the first page.
    records = [Paper("both", "Bright", "Strong.", NOW, NOW)]
    records += [paper("Weak. More.", i, i) for i in range(10, 0, -1)]
    records.append(paper("Below.", 11))
    vectors = {
        "jets": [1.0, 0.0],
        "stars": [0.0, 1.0],
        "Strong.": [1.0, 0.0],
        "Bright": [1.0, 0.0],
        "Weak. More.": [0.5, 0.0],
        "A study of pulsar timing": [0.0, 1.0],
        "Below.": [0.499, 0.0],
    }
    model = Mock()
    model.encode.side_effect = lambda items, **kwargs: np.array([vectors[t] for t in items])
    topics = ("jets", "stars")
    matches, check = utils.rank_with_comparison(records, topics, 0.65, model)
    assert [m.paper for m in matches] == records[:1]
    assert check.mode == "Semantic" and check.threshold == 0.5
    assert [m.rank for m in check.missed] == list(range(2, 11))
    assert [m.paper for m in check.missed] == list(reversed(records[2:11]))
    first = check.missed[0]
    assert (first.topic, first.score) == ("jets", 0.5)
    assert (first.primary_topic, first.primary_score) == ("stars", 0.4)
    assert [c.args[0] for c in model.encode.call_args_list] == [
        list(topics),
        [p.summary for p in records],
        [p.title for p in records],
    ]
    assert matches == rank_papers(records, topics, 0.65, model)


def test_semantic_comparison_can_surface_a_title_match_and_survive_failure():
    records = [paper("A delay.")]
    model = Mock()
    model.encode.side_effect = [np.array([[1.0]]), np.array([[0.0]]), np.array([[1.0]])]
    matches, check = utils.rank_with_comparison(records, ("pulsar",), 0.5, model, hybrid=False)
    assert matches == []
    assert check.mode == "Hybrid" and check.threshold == 0.45
    assert check.missed[0].score == pytest.approx(0.5)
    assert check.missed[0].primary_score == 0

    model.encode.side_effect = [np.array([[1.0]]), np.array([[1.0], [0.0]]), OSError()]
    records.append(paper("Noise.", 2))
    matches, check = utils.rank_with_comparison(records, ("pulsar",), 0.5, model, hybrid=False)
    assert [m.paper for m in matches] == records[:1]
    assert check is None


def test_keyword_comparison_checks_all_pages_and_preserves_zero_hit_rule():
    records = [
        Paper(str(i), "Stars", "A pulsar.", NOW - timedelta(hours=i), NOW) for i in range(12)
    ]
    records.extend(
        [
            Paper("late", "Pulsar", "A pulsar.", NOW - timedelta(days=1), NOW),
            Paper("extra", "Pulsar", "Light curves.", NOW - timedelta(days=2), NOW),
        ]
    )
    matches, check = utils.rank_with_comparison(records, ("pulsar",), 0.0)
    assert matches[-1].paper.arxiv_id == "late" and len(matches) == 13
    assert check.mode == "Title keywords" and check.threshold == 0.50
    (extra,) = check.missed
    assert extra.rank == 2 and extra.paper.arxiv_id == "extra"
    assert "No topic words" in extra.exclusion("Keyword", 0.0)


def test_terms_are_supported_by_the_scanned_text():
    papers = [
        paper("Gamma-ray bursts (GRBs) and supernovae. A supernova (SN).", 1),
        paper("Gamma-ray bursts (GRBs) and supernova (UV).", 2),
    ]
    terms = candidate_terms(papers, ("gamma ray bursts", "supernova", "grb"))
    by_name = {term.text: term for term in terms}
    assert set(by_name) == {"gamma ray burst GRB", "GRBs", "supernovae", "supernova SN", "SN"}
    assert by_name["gamma ray burst GRB"].evidence == "Gamma-ray bursts (GRBs)"
    assert all(term.source_url == papers[0].url for term in terms)
    assert all(term.evidence in papers[0].summary for term in terms)
    reverse = candidate_terms(papers, ("SN", "GRBs"))
    assert {term.text for term in reverse} == {"supernova", "Gamma-ray bursts"}
    assert not candidate_terms(papers, ("unrelated", "C++", "[.*]"))


def test_keyword_suggestions_exclude_existing_and_zero_hit_papers():
    records = [
        paper("A large language model (LLM).", 1),
        paper("A compact LLM.", 2),
        paper("Unrelated studies.", 3),
    ]
    topics = ("large language model",)
    for threshold in (0, 0.5, 1):
        matches, check = utils.rank_with_comparison(records, topics, threshold)
        assert [m.paper for m in matches] == records[:1]
        (suggestion,) = check.suggestions
        assert suggestion.additions == (records[1],)
        rerun = rank_papers(records, (*topics, suggestion.term.text), threshold)
        assert {m.paper for m in rerun} == set(records[:2])


@pytest.mark.parametrize("hybrid", [True, False])
def test_term_previews_reuse_vectors_and_match_reranking(hybrid):
    records = [paper("A pulsar.", 1), paper("Different pulsars.", 2)]
    vectors = {
        "pulsar": [1.0, 0.0],
        "pulsars": [0.0, 1.0],
        "A pulsar.": [1.0, 0.0],
        "Different pulsars.": [0.0, 1.0],
        "A study of pulsar timing": [0.0, 1.0],
    }
    model = Mock()
    model.encode.side_effect = lambda items, **kwargs: np.array([vectors[t] for t in items])
    matches, check = utils.rank_with_comparison(records, ("pulsar",), 0.55, model, hybrid=hybrid)
    assert [m.paper for m in matches] == records[:1]
    (preview,) = check.suggestions
    assert preview.additions == (records[1],)
    assert [c.args[0] for c in model.encode.call_args_list] == [
        ["pulsar"],
        [p.summary for p in records],
        [p.title for p in records],
        ["pulsars"],
    ]
    rerun = rank_papers(records, ("pulsar", preview.term.text), 0.55, model, hybrid=hybrid)
    assert {m.paper for m in rerun} == set(records)


def test_failed_term_inference_preserves_main_and_missed_papers():
    records = [paper("Pulsars.", 1), paper("A pulsar.", 2)]
    model = Mock()
    model.encode.side_effect = [
        np.array([[1.0]]),
        np.array([[0.7], [1.0]]),
        np.array([[0.0], [1.0]]),
        OSError(),
    ]
    matches, check = utils.rank_with_comparison(records, ("pulsar",), 0.60, model)
    assert [m.paper for m in matches] == records[1:]
    assert [m.paper for m in check.missed] == records[:1]
    assert check.suggestions == ()
