"""Find alternate search terms supported by the current titles and abstracts."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Term:
    text: str
    evidence: str
    source_url: str


MAX_CANDIDATES = 16
_SEPARATOR = r"[\s‐‑–-]+"
_ACRONYM = r"[A-Z][A-Z0-9]{1,7}s?"
_PLURALS = {
    "supernova": "supernovae",
    "nova": "novae",
    "nebula": "nebulae",
    "galaxy": "galaxies",
    "analysis": "analyses",
    "spectrum": "spectra",
    "matrix": "matrices",
    "index": "indices",
    "phenomenon": "phenomena",
}


def _forms(word):
    """Return singular and plural spellings to look for in the scan."""
    for singular, plural in _PLURALS.items():
        if word in (singular, plural):
            return singular, plural
    if word.endswith(("ss", "us", "is", "ics")) or len(word) < 3:
        return (word,)
    if word.endswith("ies"):
        return word[:-3] + "y", word
    if re.search(r"[^aeiou]y$", word):
        return word, word[:-1] + "ies"
    if word.endswith("s"):
        return word[:-1], word
    return word, word + "s"


def _key(text):
    return re.sub(_SEPARATOR, " ", text.casefold())


def _abbreviates(words, short):
    if len(words) > 1:
        return "".join(w[0] for w in words) == short.casefold()
    # A single word may supply several letters, e.g. supernova (SN).
    letters = iter(words[0][1:])
    return words[0].startswith(short[0].lower()) and all(c in letters for c in short[1:].lower())


def candidate_terms(papers, topics):
    """Keep the first supporting passage for each distinct term. Never span two fields."""
    existing = {_key(t) for t in topics}
    found = {}

    def add(text, match, paper):
        key = _key(text)
        if key not in existing and key not in found:
            found[key] = Term(text, match.group(), paper.url)

    patterns = []
    for topic in topics:
        words = _key(topic).split()
        if not 1 <= len(words) <= 8 or not all(w.isalnum() for w in words):
            continue
        # Also recognize a supplied acronym in a definition like "large language model (LLM)".
        acronym = re.fullmatch(_ACRONYM, topic)
        short = topic.removesuffix("s") if acronym else words[0].upper()
        if len(words) == 1 and 2 <= len(short) <= 8:
            expansion = _SEPARATOR.join(rf"(?i:{letter}\w*)" for letter in short)
            patterns.append((re.compile(rf"\b{expansion}\s+\({short}s?\)"), None, "(" + short))
            if short.isalpha() and len(short) == 2:
                # Only propose a single-word expansion if both letters occur in order.
                word = rf"(?i:{short[0]}\w*{short[1]}\w+)"
                patterns.append((re.compile(rf"\b{word}\s+\({short}s?\)"), None, "(" + short))
        if acronym:
            patterns.append((re.compile(rf"\b{short}s?\b"), None, short))
            continue
        forms = _forms(words[-1])
        phrase = _SEPARATOR.join(words[:-1] + ["(?:" + "|".join(forms) + ")"])
        pattern = rf"\b(?i:{phrase})\b(?:\s+\(({_ACRONYM})\))?"
        patterns.append((re.compile(pattern), words[:-1] + [forms[0]], None))

    for paper in papers:
        for field in (paper.title, paper.summary):
            for pattern, words, required in patterns:
                if required and required not in field:
                    continue
                for match in pattern.finditer(field):
                    observed = match.group().split("(")[0].strip()
                    add(observed, match, paper)
                    if words is not None:
                        short = (match[1] or "").removesuffix("s")
                        if short and _abbreviates(words, short):
                            add(" ".join([*words, short]), match, paper)
                            add(short, match, paper)
                    if len(found) >= MAX_CANDIDATES:
                        return tuple(found.values())[:MAX_CANDIDATES]
    return tuple(found.values())
