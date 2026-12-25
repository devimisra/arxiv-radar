"""Run the real Streamlit UI with no network or credentials."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

import arxiv
import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import utils


@pytest.fixture
def app(monkeypatch):
    st.cache_data.clear()
    st.cache_resource.clear()
    now = datetime.now(timezone.utc)
    records = [
        utils.Paper(
            f"2601.{i:05}v1",
            f"Supernova paper {i}",
            "A supernova explodes.",
            now - timedelta(hours=i + 1),
            now,
        )
        for i in range(12)
    ]
    # A recent revision of an old paper must stay outside the rolling window.
    records.append(
        utils.Paper(
            "2501.00001v2",
            "Old paper",
            "A supernova explodes.",
            now - timedelta(days=7, hours=1),
            now,
        )
    )
    monkeypatch.setattr(utils, "fetch_arxiv_papers", Mock(return_value=records))
    model = Mock()
    model.encode.side_effect = lambda texts, **kwargs: np.array([[1.0, 0.0]] * len(texts))
    monkeypatch.setattr(utils, "load_embedding_model", Mock(return_value=model))
    at = AppTest.from_file(str(Path(__file__).with_name("main.py")), default_timeout=20).run()
    assert not at.exception
    assert not utils.load_embedding_model.called
    return at


def scan(app):
    app.button(key="run_scan_btn").click().run()
    assert not app.exception


def test_scan_without_secrets_and_export_across_reruns(app):
    assert [field.label for field in app.text_input] == ["arXiv category"]
    with patch.object(st, "download_button") as download:
        scan(app)
        result = app.session_state.scan
        assert result.mode == "Hybrid"
        assert result.threshold == 0.45
        assert result.paper_count == len(result.matches) == 12
        assert len(app.expander) == 11  # Ten abstracts on the first page and the guide.
        original = download.call_args.kwargs
        assert "**Hybrid**" in original["data"]
        details = result.matches[0].breakdown.describe()
        assert details in original["data"]
        assert any(c.value == details for c in app.caption)
        assert "Supernova paper 11" in original["data"]
        assert "Old paper" not in original["data"]
        app.selectbox(key="results_page").select(2).run()
        assert len(app.expander) == 3
        app.text_input(key="arxiv_cat_input").set_value("cs.LG").run()
        assert not app.exception
        assert download.call_args.kwargs == original
        assert utils.fetch_arxiv_papers.call_count == 1
        scan(app)
        assert app.selectbox(key="results_page").value == 1
        assert "cs.LG" in download.call_args.kwargs["file_name"]


def test_abstract_only_mode_remains_available(app):
    app.radio[0].set_value("Semantic").run()
    scan(app)
    result = app.session_state.scan
    assert result.mode == "Semantic" and result.threshold == 0.50
    assert result.matches[0].breakdown is None


def test_no_model_download_in_keyword_mode(app):
    app.radio[0].set_value("Keyword")
    scan(app)
    assert app.session_state.scan.mode == "Keyword"
    assert app.session_state.scan.matches[0].excerpt == "A supernova explodes."
    assert not utils.load_embedding_model.called
    app.text_area(key="interests_input").set_value("unrelated")
    scan(app)
    assert not app.session_state.scan.matches
    assert "No abstracts" in app.info[0].value
    assert utils.fetch_arxiv_papers.call_count == 1


def test_model_failure_switches_to_labeled_keyword_search(app):
    utils.load_embedding_model.side_effect = OSError("Model offline")
    scan(app)
    result = app.session_state.scan
    assert result.mode == "Keyword fallback"
    assert result.matches[0].topic == "supernova"
    assert "keyword coverage" in app.warning[0].value
    assert "Keyword fallback" in utils.generate_markdown_report(result)
    assert result.comparison.mode == "Title keywords"


def test_extra_papers_are_optional_and_belong_to_one_scan(app):
    # A perfect abstract match with a weak title falls below a strict Hybrid cutoff.
    model = utils.load_embedding_model.return_value
    model.encode.side_effect = lambda texts, **kwargs: np.array(
        [[0.0, 1.0] if t.startswith("Supernova paper") else [1.0, 0.0] for t in texts]
    )
    app.slider(key="score_slider_Hybrid").set_value(0.85)
    with patch.object(st, "download_button") as download:
        scan(app)
        assert not app.session_state.scan.matches
        assert "What might you have missed?" in app.expander[0].label
        assert len(app.checkbox) == 10
        assert not download.called
        app.checkbox[1].check().run()
        assert not app.exception
        report = download.call_args.kwargs["data"]
        assert "0 matches from 12 papers" in report
        assert "Additional papers you selected" in report
        assert "Supernova paper 1" in report and "Supernova paper 0" not in report
        assert "Semantic #2" in report and "Below your minimum of 0.85" in report
        app.text_area(key="interests_input").set_value("different topics").run()
        assert download.call_args.kwargs["data"] == report
        assert model.encode.call_count == 3
        assert utils.fetch_arxiv_papers.call_count == 1
        download.reset_mock()
        scan(app)
        assert not any(c.value for c in app.checkbox)
        assert not download.called


def test_title_only_suggestions_can_be_added_to_a_keyword_report(app):
    app.radio[0].set_value("Keyword")
    app.text_area(key="interests_input").set_value("paper, supernova")
    records = utils.fetch_arxiv_papers.return_value
    records[0] = utils.Paper(
        "extra", "Paper about stars", "A light curve.", records[0].published, records[0].updated
    )
    with patch.object(st, "download_button") as download:
        scan(app)
        original = download.call_args.kwargs["data"]
        assert "11 matches from 12 papers" in original and "Paper about stars" not in original
        app.checkbox[0].check().run()
        app.selectbox(key="results_page").select(2).run()
        assert not app.exception
        report = download.call_args.kwargs["data"]
        assert "Title keywords #1" in report and "Paper about stars" in report
        assert "Supernova paper 11" in report
        app.checkbox[0].uncheck().run()
        assert download.call_args.kwargs["data"] == original
        assert not utils.load_embedding_model.called


def test_empty_input_and_empty_results(app):
    app.text_area(key="interests_input").set_value(" ,  ")
    scan(app)
    assert "interest" in app.error[0].value
    assert not utils.fetch_arxiv_papers.called
    app.text_area(key="interests_input").set_value("supernova")
    utils.fetch_arxiv_papers.return_value = []
    scan(app)
    assert "No new submissions" in app.info[0].value
    assert not utils.load_embedding_model.called


def test_preview_counts_overlap_and_preserves_draft_and_report(app):
    now = datetime.now(timezone.utc)
    texts = ["A pulsar.", "Pulsars in galaxies.", "Pulsars.", "Galaxies."]
    utils.fetch_arxiv_papers.return_value = [
        utils.Paper(str(i), f"Record {i}", text, now - timedelta(hours=1), now)
        for i, text in enumerate(texts)
    ]
    app.radio[0].set_value("Keyword")
    app.text_area(key="interests_input").set_value("pulsar, galaxy")
    with patch.object(st, "download_button") as download:
        scan(app)
        report = download.call_args.kwargs["data"]
        assert "1 matches from 4 papers" in report
        assert len(app.checkbox) == 2
        assert all("+2" in c.label for c in app.checkbox)
        app.checkbox[0].check()
        app.checkbox[1].check().run()
        assert any("3 new matches" in m.value for m in app.markdown)
        assert sum("Record 1" in m.value for m in app.markdown) == 1
        draft = "pulsar, galaxy, edited, pulsars"
        app.text_area(key="interests_input").set_value(draft).run()
        app.button(key="add_terms").click().run()
        assert not app.exception
        assert app.text_area(key="interests_input").value == draft + "\ngalaxies"
        assert download.call_args.kwargs["data"] == report
        assert utils.fetch_arxiv_papers.call_count == 1
        scan(app)
        assert len(app.session_state.scan.matches) == 4
        assert not app.checkbox
        assert not utils.load_embedding_model.called


def test_term_suggestions_can_rescue_empty_results_and_respect_input_limit(app):
    app.radio[0].set_value("Keyword")
    app.text_area(key="interests_input").set_value("supernovae")
    scan(app)
    assert not app.session_state.scan.matches
    app.checkbox[0].check().run()
    assert any("12 new matches" in m.value for m in app.markdown)
    app.text_area(key="interests_input").set_value("x" * 1000).run()
    assert "character limit" in app.warning[0].value
    assert not any(b.key == "add_terms" for b in app.button)


@pytest.mark.parametrize("code", [429, 503])
def test_arxiv_errors_are_distinct(app, code):
    utils.fetch_arxiv_papers.side_effect = arxiv.HTTPError("https://example.org", 0, code)
    scan(app)
    assert "scan" not in app.session_state
    if code == 429:
        assert "limiting" in app.warning[0].value
    else:
        assert "503" in app.error[0].value and not app.warning


@pytest.mark.model
def test_hybrid_scan_and_report_with_real_model(monkeypatch):
    st.cache_data.clear()
    st.cache_resource.clear()
    now = datetime.now(timezone.utc)
    evidence = "JWST detected a supernova in late-time spectroscopy."
    record = utils.Paper(
        "2601.12345v1",
        "Supernova observations",
        "We present observations. " + evidence,
        now - timedelta(hours=5),
        now,
    )
    monkeypatch.setattr(utils, "fetch_arxiv_papers", Mock(return_value=[record]))
    at = AppTest.from_file(str(Path(__file__).with_name("main.py")), default_timeout=180).run()
    at.text_area(key="interests_input").set_value("supernova detection with JWST")
    at.slider(key="score_slider_Hybrid").set_value(0.30)
    with patch.object(st, "download_button") as download:
        scan(at)
    assert at.session_state.scan.mode == "Hybrid"
    assert any(m.value == "> " + evidence for m in at.markdown)
    assert "> " + evidence in download.call_args.kwargs["data"]
