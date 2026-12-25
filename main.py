"""Streamlit interface for arXiv Radar."""

from datetime import datetime, timedelta, timezone
import logging
from math import ceil

import arxiv
import streamlit as st

from utils import (
    COMPARISON_LIMIT,
    DEFAULT_SCORES,
    HYBRID_DESCRIPTION,
    Scan,
    fetch_arxiv_papers,
    generate_markdown_report,
    load_embedding_model,
    markdown_text,
    parse_topics,
    rank_with_comparison,
    valid_category,
)

PAGE_SIZE = 10
INTEREST_LIMIT = 1000

st.set_page_config(page_title="arXiv Radar", layout="wide")


@st.cache_resource(show_spinner=False)
def get_cached_model():
    return load_embedding_model()


@st.cache_data(ttl=3600, max_entries=16, show_spinner=False)
def cached_fetch(category, start, end):
    return fetch_arxiv_papers(category, start, end)


def run_scan(category, topics, days, threshold, mode):
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)
    with st.spinner(f"Fetching recent submissions in {category}…"):
        # Cache public metadata by calendar date, then apply the exact rolling window.
        papers = [
            p
            for p in cached_fetch(category, cutoff.date(), now.date())
            if cutoff <= p.published <= now
        ]

    comparison = None
    if not papers:
        matches = []
    elif mode in ("Hybrid", "Semantic"):
        try:
            with st.spinner(f"Comparing {len(papers):,} papers with your topics…"):
                matches, comparison = rank_with_comparison(
                    papers, topics, threshold, get_cached_model(), hybrid=mode == "Hybrid"
                )
        except Exception as exc:
            # Model files or the local inference runtime can be unavailable.
            logging.warning("%s search unavailable (%s)", mode, type(exc).__name__)
            mode = "Keyword fallback"
            matches, comparison = rank_with_comparison(papers, topics, threshold)
    else:
        matches, comparison = rank_with_comparison(papers, topics, threshold)
    return Scan(category, topics, days, threshold, now, mode, len(papers), matches, comparison)


def show_match(match, number):
    paper = match.paper
    with st.container(border=True):
        st.markdown(f"#### {number}. [{markdown_text(paper.title)}]({paper.url})")
        dates = f"Submitted {paper.published:%d %b %Y}"
        if paper.updated.date() != paper.published.date():
            dates += f" · Updated {paper.updated:%d %b %Y}"
        st.caption(f"{dates} · [PDF]({paper.pdf_url})")
        st.markdown(f"**{match.score:.3f}** · Best match for **{markdown_text(match.topic)}**")
        if match.breakdown:
            st.caption(match.breakdown.describe())
        st.markdown("> " + markdown_text(match.excerpt))
        if match.keywords:
            st.caption("Keywords · " + markdown_text(" · ".join(match.keywords)))
        with st.expander("Full abstract"):
            st.markdown(markdown_text(paper.summary))


def show_comparison(scan):
    comparison = scan.comparison
    selected = set()
    if len(scan.matches) == scan.paper_count:
        return selected
    if not comparison:
        st.caption("The extra ranking was unavailable. Your search results are unchanged.")
        return selected
    count = len(comparison.missed)
    if not count:
        st.caption(
            f"No extra papers in the {comparison.mode} top {COMPARISON_LIMIT} "
            f"at a minimum score of {comparison.threshold:.2f}."
        )
        return selected
    with st.expander(
        f"What might you have missed? · {count} extra {'paper' if count == 1 else 'papers'}",
        expanded=not scan.matches,
    ):
        st.write(
            f"These papers fell outside your {scan.mode} results but ranked in the top "
            f"{COMPARISON_LIMIT} for {comparison.mode} at a minimum score of "
            f"{comparison.threshold:.2f}. Both rankings used the same submissions and topics."
        )
        if comparison.mode == "Title keywords":
            st.caption(
                "This check looks for your topic words in titles. Keyword search uses abstracts."
            )
        st.caption(
            "Choose any extra papers to include in your download. A new scan clears your selections."
        )
        for item in comparison.missed:
            paper = item.paper
            with st.container(border=True):
                st.markdown(
                    f"**[{markdown_text(paper.title)}]({paper.url})** · [PDF]({paper.pdf_url})"
                )
                st.markdown(
                    f"**{comparison.mode} #{item.rank}** · {item.score:.3f} "
                    f"for **{markdown_text(item.topic)}**"
                )
                st.caption(item.exclusion(scan.mode, scan.threshold))
                with st.popover("Full abstract"):
                    st.markdown(markdown_text(paper.summary))
                if st.checkbox(
                    "Include in download",
                    key=f"include_{scan.scanned_at.isoformat()}_{paper.arxiv_id}",
                ):
                    selected.add(paper.arxiv_id)
    return selected


def updated_interests(terms):
    draft = st.session_state.interests_input
    existing = {topic.casefold() for topic in parse_topics(draft)}
    new = [term for term in terms if term.casefold() not in existing]
    return "\n".join(filter(None, [draft, *new]))


def add_interests(terms):
    """Append to the current draft. The completed scan and its report stay unchanged."""
    updated = updated_interests(terms)
    if len(updated) <= INTEREST_LIMIT:
        st.session_state.interests_input = updated


def show_suggestions(scan):
    if not scan.comparison or not scan.comparison.suggestions:
        return
    suggestions = scan.comparison.suggestions
    flagged = {item.paper.arxiv_id for item in scan.comparison.missed}
    all_ids = {paper.arxiv_id for s in suggestions for paper in s.additions}
    total = len(all_ids)
    with st.expander(
        f"Try related search terms · {total} more {'paper' if total == 1 else 'papers'}"
    ):
        st.write(
            f"These terms come from the papers in your last scan. Each count shows new matches "
            f"at your {scan.mode} minimum of {scan.threshold:.2f}. Select terms to preview the "
            "papers they would add. Some terms find the same papers."
        )
        selected = []
        extra = {}
        for i, suggestion in enumerate(suggestions):
            term = suggestion.term
            if st.checkbox(
                f"**{markdown_text(term.text)}** · +{len(suggestion.additions)}",
                key=f"term_{scan.scanned_at.isoformat()}_{i}",
            ):
                selected.append(term.text)
                for paper in suggestion.additions:
                    extra[paper.arxiv_id] = paper
            st.caption(f"From [“{markdown_text(term.evidence)}”]({term.source_url})")
        if not selected:
            return

        count = len(extra)
        st.markdown(
            f"**{count} new {'match' if count == 1 else 'matches'}** · "
            f"{len(scan.matches) + count} total for this scan"
        )
        if count > PAGE_SIZE:
            st.caption(f"Showing the first {PAGE_SIZE} new papers.")
        preview = sorted(extra.values(), key=lambda p: p.arxiv_id in flagged, reverse=True)
        for paper in preview[:PAGE_SIZE]:
            note = " · Also in **What might you have missed?**" if paper.arxiv_id in flagged else ""
            st.markdown(f"- [{markdown_text(paper.title)}]({paper.url}){note}")

        updated = updated_interests(selected)
        if updated == st.session_state.interests_input:
            st.info("These terms are in Research interests. Start a new scan to use them.")
        elif len(updated) > INTEREST_LIMIT:
            st.warning(
                "Shorten Research interests or select fewer terms to fit the character limit."
            )
        else:
            st.button(
                "Add to research interests",
                key="add_terms",
                on_click=add_interests,
                args=(selected,),
            )
            st.caption(
                "This edits the sidebar. Start a new scan when you’re ready to update results."
            )


def show_scan(scan):
    count = len(scan.matches)
    st.subheader(f"{count:,} {'match' if count == 1 else 'matches'} in {scan.category}")
    st.caption(
        f"{scan.paper_count:,} submissions · {scan.days}d · {scan.mode} · "
        f"Minimum score {scan.threshold:.2f} · Scanned {scan.scanned_at:%d %b %Y at %H:%M UTC}"
    )
    st.markdown("**Topics** · " + markdown_text(", ".join(scan.topics)))
    if scan.mode == "Keyword fallback":
        st.warning(
            "The local model was unavailable. This scan used keyword coverage. "
            "Scores show the fraction of words from your best matching topic found in the abstract."
        )
    if not scan.paper_count:
        st.info("No new submissions found. Check the category code or try a longer date range.")
        return
    if not count:
        st.info(
            "No abstracts matched at this score. Try lowering the minimum or changing the topics."
        )
    selected = show_comparison(scan)
    show_suggestions(scan)
    if not count and not selected:
        return

    label = "Download all matches (.md)"
    if selected:
        total = count + len(selected)
        label = f"Download reading list (.md) · {total} {'paper' if total == 1 else 'papers'}"
    st.download_button(
        label,
        data=generate_markdown_report(scan, selected),
        file_name=f"ArXiv_Radar_{scan.category}_{scan.scanned_at:%Y%m%d}.md",
        mime="text/markdown",
    )

    page = 1
    if count > PAGE_SIZE:
        pages = ceil(count / PAGE_SIZE)
        page = st.selectbox(
            "Results page",
            range(1, pages + 1),
            key="results_page",
            format_func=lambda n: f"{n} of {pages}",
        )
    start = (page - 1) * PAGE_SIZE
    for number, match in enumerate(scan.matches[start : start + PAGE_SIZE], start + 1):
        show_match(match, number)


def show_guide():
    st.subheader("Find papers in your field")
    st.write(
        "Choose a category and enter a few specific topics in the sidebar. "
        "Start a scan to see the closest matches first, with a sentence from each abstract "
        "and a link to the paper."
    )
    st.markdown(
        "| Category | Example topics |\n"
        "|---|---|\n"
        "| **astro-ph.HE** · High energy astrophysics | supernova remnants, gamma-ray bursts |\n"
        "| **astro-ph.CO** · Cosmology | galaxy clusters, weak gravitational lensing |\n"
        "| **cs.LG** · Machine learning | low-rank adaptation, model quantization |\n"
        "| **cs.CL** · Language processing | machine translation, multilingual retrieval |\n"
        "| **quant-ph** · Quantum physics | single-photon sources, optical cavities |\n"
        "| **q-bio.NC** · Neurons and cognition | visual perception, neural decoding |"
    )
    st.markdown("[Browse all arXiv categories](https://arxiv.org/category_taxonomy)")


with st.sidebar:
    st.header("Search papers")
    category = st.text_input(
        "arXiv category", "astro-ph.HE", max_chars=32, key="arxiv_cat_input"
    ).strip()
    interest_text = st.text_area(
        "Research interests",
        "supernova, supernova remnants, gamma ray bursts",
        key="interests_input",
        max_chars=INTEREST_LIMIT,
        help="Separate topics with commas or new lines.",
    )
    topics = parse_topics(interest_text)
    days = st.slider("Days back", 1, 14, 7, key="days_slider")
    mode = st.radio("Search mode", list(DEFAULT_SCORES), horizontal=True)
    threshold = st.slider(
        "Minimum score",
        0.0,
        1.0,
        DEFAULT_SCORES[mode],
        0.05,
        key=f"score_slider_{mode}",
        help="Higher scores narrow the list. Each paper's strongest topic determines its score.",
    )
    if mode == "Keyword":
        st.caption("Matches words from your topics. No model download required.")
    else:
        if mode == "Hybrid":
            st.caption(HYBRID_DESCRIPTION)
        else:
            st.caption("Compares each topic with the abstract by meaning.")
        st.caption("The first scan may download the public MiniLM model.")
    run = st.button("Start radar scan", type="primary", key="run_scan_btn", width="stretch")
    st.markdown("[Source code](https://github.com/devimisra/arxiv-radar)")


st.title("arXiv Radar")
st.write(
    "Discover recent papers and see which passages match your interests. Free to use, no API key required."
)

if run:
    st.session_state.pop("scan", None)
    st.session_state.pop("results_page", None)
    if not valid_category(category):
        st.error("Enter one arXiv category code, such as astro-ph.HE or cs.LG.")
    elif not topics:
        st.error("Enter at least one research interest.")
    else:
        try:
            st.session_state.scan = run_scan(category, topics, days, threshold, mode)
        except arxiv.HTTPError as error:
            if error.status == 429:
                st.warning("arXiv is limiting requests. Please try again in a few minutes.")
            else:
                st.error(
                    f"arXiv returned HTTP {error.status}. Check the category or try again later."
                )
        except Exception:
            logging.exception("Scan failed")
            st.error("The scan could not finish. Please try again later.")

if "scan" in st.session_state:
    show_scan(st.session_state.scan)
else:
    show_guide()

with st.expander("How matching works"):
    st.markdown(
        "We search by **first submission date** in UTC. arXiv metadata can be cached for up to an hour. "
        "Each topic gets a separate score. The highest score determines the match.\n\n"
        f"**Hybrid** · {HYBRID_DESCRIPTION}. MiniLM computes cosine similarities for the title "
        "and abstract. Coverage averages the fraction of topic words found in each "
        "field, allowing for hyphens and simple plurals and ignoring common connecting words.\n\n"
        "**Semantic** uses only the abstract's cosine similarity to the topic. "
        "**Keyword** counts how many distinct words from a topic appear in the "
        "abstract and divides by the number of words in that topic. It requires at least one match.\n\n"
        "The quoted passage is the sentence closest to the winning topic. It may describe "
        "background or methods. Keywords are drawn from the paper's title and abstract. "
        "Open the paper to check its conclusions.\n\n"
        f"**What might you have missed?** We check the top {COMPARISON_LIMIT} results of a "
        "second ranking at its starting score. Hybrid checks Semantic, Semantic checks Hybrid, "
        "and Keyword checks title words. We only suggest papers missing from all pages of your scan.\n\n"
        "**Try related search terms** looks for abbreviations and word forms in the same titles "
        "and abstracts. It shows up to five suggestions that would add matches at your current "
        "scan settings. Check the linked sources for ambiguous terms."
    )
