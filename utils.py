"""Public arXiv metadata, local ranking and extractive paper previews."""

import logging
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from threading import Lock

import arxiv
import numpy as np

from terminology import Term, candidate_terms


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_SCORES = {"Hybrid": 0.45, "Semantic": 0.50, "Keyword": 0.50}
COMPARISON_LIMIT = 10
TITLE_WEIGHT, ABSTRACT_WEIGHT, WORD_WEIGHT = 0.40, 0.40, 0.20
HYBRID_DESCRIPTION = (
    f"{TITLE_WEIGHT:.0%} title similarity · {ABSTRACT_WEIGHT:.0%} abstract similarity · "
    f"{WORD_WEIGHT:.0%} word coverage"
)
MODEL_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
# Only the CPU model, tokenizer and pooling configuration are needed.
MODEL_FILES = (
    "config.json",
    "config_sentence_transformers.json",
    "modules.json",
    "sentence_bert_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "1_Pooling/config.json",
    "model.safetensors",
)

# Share both the request clock and the connection across Streamlit sessions.
_client = arxiv.Client(page_size=250, delay_seconds=3.1, num_retries=2)
_fetch_lock = Lock()


@dataclass(frozen=True)
class Paper:
    arxiv_id: str
    title: str
    summary: str
    published: datetime
    updated: datetime

    @property
    def url(self):
        return f"https://arxiv.org/abs/{self.arxiv_id}"

    @property
    def pdf_url(self):
        return f"https://arxiv.org/pdf/{self.arxiv_id}"


@dataclass(frozen=True)
class HybridScore:
    title: float
    abstract: float
    coverage: float

    def describe(self):
        return (
            f"Title similarity {self.title:.3f} · Abstract similarity {self.abstract:.3f} · "
            f"Word coverage {self.coverage:.3f}"
        )


@dataclass(frozen=True)
class Match:
    paper: Paper
    score: float
    topic: str
    excerpt: str
    keywords: tuple[str, ...]
    breakdown: HybridScore | None = None


@dataclass(frozen=True)
class MissedPaper:
    paper: Paper
    rank: int
    topic: str
    score: float
    primary_topic: str
    primary_score: float

    def exclusion(self, mode, threshold):
        if mode.startswith("Keyword") and self.primary_score == 0:
            return f"{mode} · No topic words in the abstract."
        # A score just below the cutoff can round up to it at display precision.
        score = f"{self.primary_score:.3f}"
        if float(score) >= threshold:
            return f"{mode} · Just below {threshold:.2f} for {markdown_text(self.primary_topic)}"
        return (
            f"{mode} · {score} for {markdown_text(self.primary_topic)} "
            f"· Below your minimum of {threshold:.2f}"
        )


@dataclass(frozen=True)
class Suggestion:
    term: Term
    additions: tuple[Paper, ...]


@dataclass(frozen=True)
class Comparison:
    mode: str
    threshold: float
    missed: tuple[MissedPaper, ...]
    suggestions: tuple[Suggestion, ...] = ()


@dataclass(frozen=True)
class Scan:
    category: str
    topics: tuple[str, ...]
    days: int
    threshold: float
    scanned_at: datetime
    mode: str
    paper_count: int
    matches: list[Match]
    comparison: Comparison | None = None


def parse_topics(text):
    """Keep the original spelling of each distinct topic."""
    topics = {}
    for item in re.split(r"[,\n]", text):
        topic = " ".join(item.split())
        if re.search(r"\w", topic):
            topics.setdefault(topic.casefold(), topic)
    return tuple(topics.values())


def valid_category(category):
    return bool(re.fullmatch(r"[a-z]+(?:-[a-z]+)*(?:\.[A-Za-z0-9-]+)?", category))


def fetch_arxiv_papers(category: str, start: date, end: date) -> list[Paper]:
    """Page through first submissions on the given UTC dates, inclusive."""
    if not valid_category(category) or start > end:
        raise ValueError("Invalid arXiv category or date range.")
    search = arxiv.Search(
        query=f"cat:{category} AND submittedDate:[{start:%Y%m%d}0000 TO {end:%Y%m%d}2359]",
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
        max_results=None,
    )
    papers = {}
    with _fetch_lock:
        for result in _client.results(search):
            paper_id = result.get_short_id()
            summary = " ".join(result.summary.split())
            published = result.published.astimezone(timezone.utc)
            if not summary or not start <= published.date() <= end:
                continue
            papers[paper_id] = Paper(
                paper_id,
                " ".join(result.title.split()),
                summary,
                published,
                result.updated.astimezone(timezone.utc),
            )
    return list(papers.values())


def load_embedding_model(*, local_files_only=False):
    """Reuse the pinned snapshot or download public files anonymously."""
    from huggingface_hub import hf_hub_download
    from sentence_transformers import SentenceTransformer

    # A full revision lets the Hub reuse cached files without a metadata request.
    files = {
        name: hf_hub_download(
            MODEL_ID,
            name,
            revision=MODEL_REVISION,
            local_files_only=local_files_only,
            token=False,
        )
        for name in MODEL_FILES
    }
    snapshot = Path(files["model.safetensors"]).parent
    return SentenceTransformer(str(snapshot), device="cpu", local_files_only=True, token=False)


def _sentences(text):
    """Preserve source text, including decimals and common scientific abbreviations."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = []
    for part in parts:
        if sentences and re.search(
            r"\b(?:e\.g|i\.e|et al|figs?|eqs?|dr|vs)\.$", sentences[-1], re.I
        ):
            sentences[-1] += " " + part
        else:
            sentences.append(part)
    return sentences


def _words(text):
    return set(re.findall(r"[^\W_]+", text.casefold()))


def _keywords(paper):
    """Prefer recurring phrases and terms that also appear in the title."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    stop = ENGLISH_STOP_WORDS.union(
        {
            "analysis",
            "approach",
            "based",
            "data",
            "different",
            "find",
            "method",
            "new",
            "paper",
            "present",
            "propose",
            "results",
            "show",
            "study",
            "using",
        }
    )
    counts = Counter()
    spelling = {}
    for text, weight in ((paper.title, 2), (paper.summary, 1)):
        previous = None
        for word in re.findall(r"[\w]+(?:[-/][\w]+)*|[^\w\s]", text):
            if len(word) < 3 or word.casefold() in stop or not any(c.isalpha() for c in word):
                previous = None
                continue
            for phrase in [word, previous + " " + word] if previous else [word]:
                key = phrase.casefold()
                counts[key] += weight
                spelling.setdefault(key, phrase)
            previous = word

    selected = []
    used = set()

    def phrase_weight(key):
        return counts[key] * (1.5 if " " in key else 1)

    for key in sorted(counts, key=phrase_weight, reverse=True):
        if not used.intersection(key.split()):
            selected.append(spelling[key])
            used.update(key.split())
        if len(selected) == 3:
            break
    return tuple(selected)


def _encode(model, texts):
    return model.encode(
        list(texts),
        batch_size=16,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )


def _keyword_scores(texts, topics):
    topic_words = [_words(topic) for topic in topics]
    scores = np.zeros((len(texts), len(topics)))
    for i, text in enumerate(texts):
        words = _words(text)
        for j, topic in enumerate(topic_words):
            scores[i, j] = len(words & topic) / max(1, len(topic))
    return scores


def _keyword_matches(papers, topics, threshold, scores):
    for paper, row in zip(papers, scores):
        best = int(row.argmax())
        score = float(row[best])
        if not score or score < threshold:
            continue
        words = _words(topics[best])
        excerpt = max(_sentences(paper.summary), key=lambda s: len(_words(s) & words))
        yield Match(paper, score, topics[best], excerpt, _keywords(paper))


def _hybrid_terms(text):
    """Match hyphenated phrases and simple plurals like 'remnants' and 'bursts'."""
    words = _words(text) - {"a", "an", "the", "of", "on", "in", "for", "and", "by", "to", "with"}
    return {
        (
            word[:-1]
            if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "is", "us", "ics"))
            else word
        )
        for word in words
    }


def _word_coverage(titles, abstracts, topics):
    """Average distinct topic-word coverage in each field, independently per topic."""
    queries = [_hybrid_terms(topic) for topic in topics]
    coverage = np.zeros((len(titles), len(queries)), dtype=np.float32)
    for i, (title, abstract) in enumerate(zip(titles, abstracts)):
        title_words, abstract_words = _hybrid_terms(title), _hybrid_terms(abstract)
        for j, query in enumerate(queries):
            if query:
                hits = len(query & title_words) + len(query & abstract_words)
                coverage[i, j] = hits / (2 * len(query))
    return coverage


def _titles(papers):
    # arxiv.py uses "0" for a missing title. Keep all the evidence in the abstract then.
    return [p.title if p.title.strip() not in ("", "0") else p.summary for p in papers]


def _hybrid_scores(papers, topics, title_vectors, topic_vectors, abstract_scores):
    title_scores = np.clip(title_vectors @ topic_vectors.T, -1.0, 1.0)
    coverage = _word_coverage(_titles(papers), [p.summary for p in papers], topics)
    # Combine evidence for the SAME topic before picking the winning topic.
    scores = np.clip(
        TITLE_WEIGHT * title_scores + ABSTRACT_WEIGHT * abstract_scores + WORD_WEIGHT * coverage,
        -1.0,
        1.0,
    )
    return scores, (title_scores, abstract_scores, coverage)


def _semantic_matches(papers, topics, threshold, model, topic_vectors, scores, components):
    candidates = []
    for i, (paper, row) in enumerate(zip(papers, scores)):
        best = int(row.argmax())
        score = float(row[best])
        if score >= threshold:
            breakdown = None
            if components:
                breakdown = HybridScore(*(float(field[i, best]) for field in components))
            candidates.append((paper, best, score, breakdown, _sentences(paper.summary)))

    # Encode sentences only for matches. Bound the temporary matrix on broad scans.
    for offset in range(0, len(candidates), 64):
        batch = candidates[offset : offset + 64]
        texts = [s for *_, parts in batch if len(parts) > 1 for s in parts]
        sentence_vectors = iter(_encode(model, texts)) if texts else iter(())
        for paper, best, score, breakdown, sentences in batch:
            if len(sentences) == 1:
                excerpt = sentences[0]
            else:
                similarities = [next(sentence_vectors) @ topic_vectors[best] for _ in sentences]
                excerpt = sentences[int(np.argmax(similarities))]
            yield Match(paper, score, topics[best], excerpt, _keywords(paper), breakdown)


def _suggestions(
    papers, topics, threshold, included, missed, model, abstract_vectors, title_vectors
):
    """Score only the extra terms. A paper qualifies if any topic clears the cutoff."""
    terms = candidate_terms(papers, topics)
    if not terms:
        return ()
    queries = [term.text for term in terms]
    if model is None:
        scores = _keyword_scores([p.summary for p in papers], queries)
    else:
        vectors = _encode(model, queries)
        scores = np.clip(abstract_vectors @ vectors.T, -1.0, 1.0)
        if title_vectors is not None:
            scores, _ = _hybrid_scores(papers, queries, title_vectors, vectors, scores)

    flagged = {m.paper.arxiv_id for m in missed}
    suggestions = []
    seen = set()
    for term, column in zip(terms, scores.T):
        extra = [
            i
            for i, score in enumerate(column)
            if papers[i].arxiv_id not in included
            and float(score) >= threshold
            and (model is not None or score > 0)
        ]
        ids = frozenset(papers[i].arxiv_id for i in extra)
        if not ids or ids in seen:
            continue
        seen.add(ids)
        extra.sort(
            key=lambda i: (papers[i].arxiv_id in flagged, column[i], papers[i].published),
            reverse=True,
        )
        suggestions.append(Suggestion(term, tuple(papers[i] for i in extra)))

    def priority(suggestion):
        recovered = sum(p.arxiv_id in flagged for p in suggestion.additions)
        return recovered, len(suggestion.additions)

    return tuple(sorted(suggestions, key=priority, reverse=True)[:5])


def _compare(papers, topics, included, primary, alternative, cutoff):
    """Take the other ranking's first page before excluding every primary match."""
    scores = alternative.max(axis=1)
    ranked = sorted(
        (i for i, score in enumerate(scores) if float(score) >= cutoff),
        key=lambda i: (scores[i], papers[i].published),
        reverse=True,
    )
    missed = []
    for rank, i in enumerate(ranked[:COMPARISON_LIMIT], 1):
        if papers[i].arxiv_id in included:
            continue
        missed.append(
            MissedPaper(
                papers[i],
                rank,
                topics[int(alternative[i].argmax())],
                float(scores[i]),
                topics[int(primary[i].argmax())],
                float(primary[i].max()),
            )
        )
    return tuple(missed)


def _rank(papers, topics, threshold, model, hybrid, compare):
    if not papers or not topics:
        return [], None
    abstracts = [p.summary for p in papers]
    abstract_vectors = title_vectors = None
    if model is None:
        scores = _keyword_scores(abstracts, topics)
        candidates = _keyword_matches(papers, topics, threshold, scores)
    else:
        topic_vectors = _encode(model, topics)
        abstract_vectors = _encode(model, abstracts)
        abstract_scores = np.clip(abstract_vectors @ topic_vectors.T, -1.0, 1.0)
        scores, components = abstract_scores, None
        if hybrid:
            title_vectors = _encode(model, _titles(papers))
            scores, components = _hybrid_scores(
                papers, topics, title_vectors, topic_vectors, abstract_scores
            )
        candidates = _semantic_matches(
            papers, topics, threshold, model, topic_vectors, scores, components
        )
    matches = sorted(candidates, key=lambda m: (m.score, m.paper.published), reverse=True)
    if not compare:
        return matches, None

    # Reuse the same submissions and vectors for all checks.
    if model is None:
        mode, cutoff = "Title keywords", DEFAULT_SCORES["Keyword"]
    elif hybrid:
        mode, cutoff = "Semantic", DEFAULT_SCORES["Semantic"]
    else:
        mode, cutoff = "Hybrid", DEFAULT_SCORES["Hybrid"]
    if len(matches) == len(papers):
        return matches, Comparison(mode, cutoff, ())

    if model is None:
        titles = [p.title if p.title.strip() != "0" else "" for p in papers]
        alternative = _keyword_scores(titles, topics)
    elif hybrid:
        alternative = abstract_scores
    else:
        try:
            alternative, _ = _hybrid_scores(
                papers, topics, _encode(model, _titles(papers)), topic_vectors, abstract_scores
            )
        except Exception as exc:
            # A failed title comparison must not replace a successful Semantic scan.
            logging.warning("Hybrid comparison unavailable (%s)", type(exc).__name__)
            return matches, None
    included = {m.paper.arxiv_id for m in matches}
    missed = _compare(papers, topics, included, scores, alternative, cutoff)
    try:
        suggestions = _suggestions(
            papers, topics, threshold, included, missed, model, abstract_vectors, title_vectors
        )
    except Exception as exc:
        # A failed extra batch must not switch a completed scan to Keyword fallback.
        logging.warning("Topic previews unavailable (%s)", type(exc).__name__)
        suggestions = ()
    return matches, Comparison(mode, cutoff, missed, suggestions)


def rank_with_comparison(
    papers, topics, threshold, model=None, *, hybrid=True
) -> tuple[list[Match], Comparison | None]:
    """Return normal matches and a separate check for papers the scan excluded."""
    return _rank(papers, topics, threshold, model, hybrid, compare=True)


def rank_papers(papers, topics, threshold, model=None, *, hybrid=True) -> list[Match]:
    """Score each abstract against its strongest topic and quote its closest sentence.

    With a model, combine title, abstract and keyword evidence by default.
    Pass hybrid=False for abstract-only cosine similarity. Without a model,
    use the fraction of distinct topic words in the abstract.
    """
    matches, _ = _rank(papers, topics, threshold, model, hybrid, compare=False)
    return matches


def markdown_text(text):
    """Render a title, topic or abstract as text, even when it contains Markdown."""
    return re.sub(r"([\\`*_\[\]<>|])", r"\\\1", text)


def generate_markdown_report(scan: Scan, selected_ids=()):
    """Use only the completed scan so sidebar edits cannot relabel old results."""
    lines = [
        "# arXiv Radar",
        f"**{scan.category}** · {scan.scanned_at:%Y-%m-%d %H:%M UTC} · Last {scan.days} days",
        f"**Topics** · {markdown_text(', '.join(scan.topics))}",
        f"**{scan.mode}** · Minimum score {scan.threshold:.2f} · "
        f"{len(scan.matches)} matches from {scan.paper_count} papers",
    ]
    if scan.mode == "Hybrid":
        lines.append(HYBRID_DESCRIPTION)
    for match in scan.matches:
        paper = match.paper
        lines.extend(
            [
                "---",
                f"## [{markdown_text(paper.title)}]({paper.url})",
                f"**Submitted** {paper.published:%Y-%m-%d} · **Updated** {paper.updated:%Y-%m-%d} · "
                f"[PDF]({paper.pdf_url})",
                f"**Best match** · {markdown_text(match.topic)} · {match.score:.3f}",
            ]
        )
        if match.breakdown:
            lines.append(match.breakdown.describe())
        if match.keywords:
            lines.append("**Keywords** · " + markdown_text(", ".join(match.keywords)))
        lines.extend(
            [
                "**Matching excerpt**",
                "> " + markdown_text(match.excerpt),
                "**Abstract**",
                markdown_text(paper.summary),
            ]
        )
    if scan.comparison:
        comparison = scan.comparison
        extras = [m for m in comparison.missed if m.paper.arxiv_id in selected_ids]
        if extras:
            lines.extend(
                [
                    "---",
                    "## Additional papers you selected",
                    f"{comparison.mode} top {COMPARISON_LIMIT} · Minimum score {comparison.threshold:.2f}",
                ]
            )
        for item in extras:
            paper = item.paper
            lines.extend(
                [
                    f"### [{markdown_text(paper.title)}]({paper.url})",
                    f"**Submitted** {paper.published:%Y-%m-%d} · **Updated** {paper.updated:%Y-%m-%d} · "
                    f"[PDF]({paper.pdf_url})",
                    f"**{comparison.mode} #{item.rank}** · {markdown_text(item.topic)} · {item.score:.3f}",
                    item.exclusion(scan.mode, scan.threshold),
                    "**Abstract**",
                    markdown_text(paper.summary),
                ]
            )
    return "\n\n".join(lines) + "\n"
