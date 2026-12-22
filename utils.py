"""Public arXiv metadata, local ranking and extractive paper previews."""

import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from threading import Lock

import arxiv
import numpy as np


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_SCORES = {"Hybrid": 0.45, "Semantic": 0.50, "Keyword": 0.50}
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
class Scan:
    category: str
    topics: tuple[str, ...]
    days: int
    threshold: float
    scanned_at: datetime
    mode: str
    paper_count: int
    matches: list[Match]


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


def _keyword_matches(papers, topics, threshold):
    topic_words = [_words(topic) for topic in topics]
    for paper in papers:
        words = _words(paper.summary)
        scores = [len(words & topic) / max(1, len(topic)) for topic in topic_words]
        best = max(range(len(topics)), key=scores.__getitem__)
        if not scores[best] or scores[best] < threshold:
            continue
        excerpt = max(_sentences(paper.summary), key=lambda s: len(_words(s) & topic_words[best]))
        yield Match(paper, scores[best], topics[best], excerpt, _keywords(paper))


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


def _semantic_matches(papers, topics, threshold, model, hybrid):
    topic_vectors = _encode(model, topics)
    abstracts = [p.summary for p in papers]
    abstract_scores = np.clip(_encode(model, abstracts) @ topic_vectors.T, -1.0, 1.0)
    if hybrid:
        # arxiv.py uses "0" for a missing title. Keep all the evidence in the abstract then.
        titles = [p.title if p.title.strip() not in ("", "0") else p.summary for p in papers]
        title_scores = np.clip(_encode(model, titles) @ topic_vectors.T, -1.0, 1.0)
        coverage = _word_coverage(titles, abstracts, topics)
        # Combine evidence for the SAME topic before picking the winning topic.
        scores = np.clip(
            TITLE_WEIGHT * title_scores
            + ABSTRACT_WEIGHT * abstract_scores
            + WORD_WEIGHT * coverage,
            -1.0,
            1.0,
        )
    else:
        scores = abstract_scores

    candidates = []
    for i, (paper, row) in enumerate(zip(papers, scores)):
        best = int(row.argmax())
        score = float(row[best])
        if score >= threshold:
            breakdown = None
            if hybrid:
                breakdown = HybridScore(
                    float(title_scores[i, best]),
                    float(abstract_scores[i, best]),
                    float(coverage[i, best]),
                )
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


def rank_papers(papers, topics, threshold, model=None, *, hybrid=True) -> list[Match]:
    """Score each abstract against its strongest topic and quote its closest sentence.

    With a model, combine title, abstract and keyword evidence by default.
    Pass hybrid=False for abstract-only cosine similarity. Without a model,
    use the fraction of distinct topic words in the abstract.
    """
    if not papers or not topics:
        return []
    if model is None:
        matches = _keyword_matches(papers, topics, threshold)
    else:
        matches = _semantic_matches(papers, topics, threshold, model, hybrid)
    return sorted(matches, key=lambda m: (m.score, m.paper.published), reverse=True)


def markdown_text(text):
    """Render a title, topic or abstract as text, even when it contains Markdown."""
    return re.sub(r"([\\`*_\[\]<>|])", r"\\\1", text)


def generate_markdown_report(scan: Scan):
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
    return "\n\n".join(lines) + "\n"
