"""SHA-256 provenance snapshots, claim extraction, citation graph, and quote verification."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could",
        "did", "do", "does", "for", "from", "had", "has", "have", "how", "in", "into",
        "is", "it", "its", "may", "might", "more", "most", "of", "on", "or", "our", "out",
        "over", "should", "so", "such", "than", "that", "the", "their", "them", "then",
        "there", "these", "they", "this", "those", "through", "to", "under", "up", "use",
        "used", "using", "was", "we", "were", "what", "when", "where", "which", "who",
        "will", "with", "would", "you", "your",
    }
)

NEGATION_WORDS = frozenset(
    {
        "no", "not", "never", "none", "neither", "nor", "without", "cannot", "cant",
        "don't", "dont", "doesn't", "doesnt", "isn't", "isnt", "aren't", "arent",
        "deprecated", "removed", "unsupported", "disabled", "fails", "false",
    }
)

_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'])")
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9._/\-]*")


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp with second precision."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_digest(text: str) -> str:
    """Return deterministic SHA-256 provenance digest for normalized text."""
    normalized = text.replace("\r\n", "\n").strip()
    return f"sha256:{hashlib.sha256(normalized.encode('utf-8')).hexdigest()}"


def write_snapshot(
    snapshot_dir: Path,
    *,
    source_id: str,
    url: str,
    title: str,
    markdown: str,
    digest: str,
    fetched_at: str,
) -> str:
    """Persist a deterministic markdown snapshot with YAML provenance frontmatter."""
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", f"{source_id}_{urlparse(url).netloc}")[:64].strip("_")
    out_path = snapshot_dir / f"{slug}_{digest.split(':')[-1][:12]}.md"
    frontmatter = (
        "---\n"
        f"source_id: {source_id}\n"
        f"url: {url}\n"
        f"title: {title.replace(':', ' -')}\n"
        f"fetched_at: {fetched_at}\n"
        f"sha256: {digest}\n"
        "---\n\n"
    )
    out_path.write_text(frontmatter + markdown.strip() + "\n", encoding="utf-8")
    return str(out_path)


def strip_markdown_for_matching(text: str) -> str:
    """Convert markdown inline formatting into clean plain text for NLP/lexical matching."""
    cleaned = _MD_LINK_RE.sub(r"\1", text)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[*_~#>]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def extract_candidate_sentences(markdown: str) -> list[str]:
    """Split scraped markdown into clean, verbatim candidate prose sentences."""
    no_code = _CODE_FENCE_RE.sub("\n", markdown)
    candidates: list[str] = []
    seen: set[str] = set()

    for raw_line in no_code.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Skip pure headings, table dividers, images, and tiny nav bullets.
        if line.startswith(("#", "![", "|---", "---", "===")):
            continue
        if line.startswith(("- ", "* ", "+ ")):
            line = line[2:].strip()
        elif re.match(r"^\d+\.\s+", line):
            line = re.sub(r"^\d+\.\s+", "", line).strip()

        for sentence in _SENTENCE_SPLIT_RE.split(line):
            cleaned = strip_markdown_for_matching(sentence)
            if len(cleaned) < 28 or len(cleaned) > 420:
                continue
            # Filter noisy nav/footer fragments without alphabetic substance.
            alpha_chars = sum(c.isalpha() for c in cleaned)
            if alpha_chars < 20:
                continue
            key = cleaned.lower()
            if key not in seen:
                seen.add(key)
                candidates.append(cleaned)

    return candidates


def tokenize_terms(text: str) -> list[str]:
    """Extract normalized lowercase content tokens (preserving versions/numbers)."""
    raw_tokens = _WORD_RE.findall(text.lower())
    return [tok.strip(".,;:-_/") for tok in raw_tokens if len(tok.strip(".,;:-_/")) >= 2 and tok not in STOPWORDS]


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def _has_negation(text: str) -> bool:
    tokens = set(re.findall(r"[a-z']+", text.lower()))
    return bool(tokens & NEGATION_WORDS)


def extract_key_claims(markdown: str, query: str, *, max_claims: int = 4) -> list[str]:
    """Extract the most informative, query-relevant factual statements from a document."""
    sentences = extract_candidate_sentences(markdown)
    if not sentences:
        return []

    query_terms = set(tokenize_terms(query))
    scored: list[tuple[float, int, str]] = []

    for idx, sent in enumerate(sentences):
        sent_tokens = set(tokenize_terms(sent))
        if not sent_tokens:
            continue
        overlap = len(query_terms & sent_tokens) / max(1, len(query_terms))
        # Favor statements containing concrete numbers, API paths, or technical terms.
        concrete_bonus = 0.15 if re.search(r"(\d+|/v\d+/|api|sdk|mcp|sha-?256|json|http)", sent.lower()) else 0.0
        # Slight preference for earlier summary sentences.
        position_bonus = max(0.0, 0.12 - (idx * 0.005))
        score = overlap + concrete_bonus + position_bonus
        scored.append((score, idx, sent))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [sent for _, _, sent in scored[:max_claims]]


def extract_links_from_markdown(markdown: str) -> list[str]:
    """Extract unique HTTP(S) URLs referenced inside markdown content."""
    urls: list[str] = []
    seen: set[str] = set()
    for match in _URL_RE.findall(markdown):
        cleaned = match.rstrip(".,;:)")
        if cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
    return urls


def extract_headings(markdown: str, *, max_headings: int = 20) -> list[str]:
    """Extract markdown section headings for compact docs indexing."""
    headings: list[str] = []
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title and title not in headings:
                headings.append(title)
                if len(headings) >= max_headings:
                    break
    return headings


def count_code_blocks(markdown: str) -> int:
    """Count fenced code blocks in markdown content."""
    return len(_CODE_FENCE_RE.findall(markdown))


@dataclass(frozen=True)
class EvidenceQuote:
    """A verbatim quote extracted from a source document with alignment metrics."""

    quote: str
    score: float
    matched_terms: list[str]
    polarity_conflict: bool


def evaluate_claim_against_markdown(
    claim: str,
    markdown: str,
    *,
    max_quotes: int = 3,
) -> dict[str, Any]:
    """Verify a factual claim against scraped markdown and return verbatim evidence quotes."""
    claim_tokens = tokenize_terms(claim)
    claim_term_set = set(claim_tokens)
    claim_bigrams = _bigrams(claim_tokens)
    claim_numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", claim))
    claim_negated = _has_negation(claim)

    sentences = extract_candidate_sentences(markdown)
    if not sentences or not claim_term_set:
        return {
            "verdict": "insufficient_evidence",
            "confidence": 0.0,
            "matched_terms": [],
            "missing_terms": sorted(claim_term_set),
            "evidence_quotes": [],
        }

    ranked: list[EvidenceQuote] = []
    for sentence in sentences:
        sent_tokens = tokenize_terms(sentence)
        sent_term_set = set(sent_tokens)
        matched = sorted(claim_term_set & sent_term_set)
        if not matched:
            continue

        term_recall = len(matched) / len(claim_term_set)
        sent_bigrams = _bigrams(sent_tokens)
        bigram_recall = (len(claim_bigrams & sent_bigrams) / len(claim_bigrams)) if claim_bigrams else 0.0

        number_bonus = 0.0
        if claim_numbers:
            sent_numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", sentence))
            matched_nums = claim_numbers & sent_numbers
            number_bonus = 0.2 * (len(matched_nums) / len(claim_numbers))

        score = min(1.0, (0.70 * term_recall) + (0.20 * bigram_recall) + number_bonus)
        polarity_conflict = (_has_negation(sentence) != claim_negated) and term_recall >= 0.45

        ranked.append(
            EvidenceQuote(
                quote=sentence,
                score=round(score, 3),
                matched_terms=matched,
                polarity_conflict=polarity_conflict,
            )
        )

    ranked.sort(key=lambda q: (-q.score, -len(q.matched_terms)))
    top_quotes = ranked[: max(1, int(max_quotes))]

    if not top_quotes:
        return {
            "verdict": "insufficient_evidence",
            "confidence": 0.0,
            "matched_terms": [],
            "missing_terms": sorted(claim_term_set),
            "evidence_quotes": [],
        }

    best = top_quotes[0]
    union_matched = sorted({term for q in top_quotes for term in q.matched_terms})
    missing_terms = sorted(claim_term_set - set(union_matched))
    union_coverage = len(union_matched) / len(claim_term_set)

    if best.polarity_conflict and best.score >= 0.50:
        verdict = "contradicted"
        confidence = round(min(0.95, 0.55 + (best.score * 0.40)), 3)
    elif best.score >= 0.62 or (best.score >= 0.50 and union_coverage >= 0.75):
        verdict = "supported"
        confidence = round(min(0.98, max(best.score, union_coverage * 0.9)), 3)
    elif best.score >= 0.35 or union_coverage >= 0.45:
        verdict = "partially_supported"
        confidence = round(max(best.score, union_coverage * 0.7), 3)
    else:
        verdict = "insufficient_evidence"
        confidence = round(best.score, 3)

    return {
        "verdict": verdict,
        "confidence": confidence,
        "matched_terms": union_matched,
        "missing_terms": missing_terms,
        "evidence_quotes": [
            {
                "quote": q.quote,
                "score": q.score,
                "matched_terms": q.matched_terms,
                "polarity_conflict": q.polarity_conflict,
            }
            for q in top_quotes
        ],
    }


def build_citation_graph(
    topic: str,
    sources: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a structured JSON citation graph linking topic -> sources -> claims."""
    nodes: list[dict[str, Any]] = [{"id": "T0", "type": "topic", "label": topic}]
    edges: list[dict[str, Any]] = []

    url_to_source_id = {src["url"].rstrip("/"): src["id"] for src in sources}

    for src in sources:
        sid = src["id"]
        nodes.append(
            {
                "id": sid,
                "type": "source",
                "title": src["title"],
                "url": src["url"],
                "bucket": src["source_bucket"],
                "sha256": src["sha256"],
                "fetched_at": src["fetched_at"],
            }
        )
        edges.append({"from": "T0", "to": sid, "relation": "HAS_SOURCE"})

        for c_idx, claim_text in enumerate(src.get("claims", []), start=1):
            cid = f"{sid}_C{c_idx}"
            nodes.append(
                {
                    "id": cid,
                    "type": "claim",
                    "text": claim_text,
                    "source_id": sid,
                }
            )
            edges.append({"from": cid, "to": sid, "relation": "CITES"})

        # Add cross-reference edges if one source links directly to another source in the pack.
        for outbound in src.get("outbound_urls", []):
            target_id = url_to_source_id.get(outbound.rstrip("/"))
            if target_id and target_id != sid:
                edges.append({"from": sid, "to": target_id, "relation": "CROSS_REFERENCES"})

    return {"nodes": nodes, "edges": edges}


def render_research_markdown(result: dict[str, Any]) -> str:
    """Render a compact, citation-backed Markdown dossier with provenance table."""
    lines: list[str] = [
        f"# Research Dossier: {result['query']}",
        "",
        f"- **Generated (UTC):** `{result['generated_at']}`",
        f"- **Sources Indexed:** `{len(result['sources'])}`",
        f"- **Claims Extracted:** `{result['stats']['claim_count']}`",
        "",
        "## Grounded Claims",
        "",
    ]

    any_claims = False
    for src in result["sources"]:
        for claim in src["claims"]:
            any_claims = True
            lines.append(f"- {claim} [{src['id']}]")
    if not any_claims:
        lines.append("- _No prose claims extracted from the fetched pages._")

    lines.extend(
        [
            "",
            "## Provenance Manifest",
            "",
            "| ID | Title | Bucket | SHA-256 Digest | URL |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for src in result["sources"]:
        safe_title = src["title"].replace("|", "\\|")[:60]
        short_hash = src["sha256"].split(":")[-1][:12]
        lines.append(f"| `{src['id']}` | {safe_title} | `{src['source_bucket']}` | `sha256:{short_hash}...` | {src['url']} |")

    return "\n".join(lines) + "\n"
