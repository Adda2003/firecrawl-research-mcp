"""High-level Firecrawl agent workflows exposed via both MCP tools and CLI."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .client import FirecrawlClient, FirecrawlError
from .provenance import (
    build_citation_graph,
    count_code_blocks,
    evaluate_claim_against_markdown,
    extract_headings,
    extract_key_claims,
    extract_links_from_markdown,
    render_research_markdown,
    sha256_digest,
    utc_now_iso,
    write_snapshot,
)


def research_topic(
    query: str,
    *,
    client: FirecrawlClient | None = None,
    limit: int = 5,
    categories: list[str] | None = None,
    sources: list[str] | None = None,
    max_claims_per_source: int = 4,
    snapshot_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Search + scrape live sources, extract structured claims, and emit a SHA-256 citation graph."""
    if not query or not query.strip():
        raise ValueError("query must be a non-empty string")

    fc = client or FirecrawlClient()
    generated_at = utc_now_iso()
    search_hits = fc.search(
        query.strip(),
        limit=limit,
        sources=sources,
        categories=categories,
        scrape_markdown=True,
        only_main_content=True,
    )

    per_bucket_cap = max(1, int(limit))
    buckets: dict[str, list[Any]] = {}
    for hit in search_hits:
        bucket_list = buckets.setdefault(hit.source_bucket, [])
        if len(bucket_list) < per_bucket_cap:
            bucket_list.append(hit)

    selected_hits: list[Any] = []
    for idx in range(per_bucket_cap):
        for bucket_list in buckets.values():
            if idx < len(bucket_list):
                selected_hits.append(bucket_list[idx])

    snap_path = Path(snapshot_dir) if snapshot_dir else None
    indexed_sources: list[dict[str, Any]] = []
    warnings: list[str] = []

    for idx, hit in enumerate(selected_hits, start=1):
        source_id = f"S{idx}"
        markdown = hit.markdown.strip()
        title = hit.title
        url = hit.url
        description = hit.description

        # For structured paper hits, ground directly on the returned abstract without wasting a /v2/scrape call.
        if hit.source_bucket == "papers" and description and not markdown:
            markdown = description
        # Fallback to live Scrape if Search did not inline full page markdown.
        elif len(markdown) < 120:
            try:
                scraped = fc.scrape(url, formats=["markdown"], only_main_content=True)
                if scraped.markdown:
                    markdown = scraped.markdown
                if scraped.title and (not title or title == url):
                    title = scraped.title
                if scraped.description and not description:
                    description = scraped.description
            except FirecrawlError as exc:
                warnings.append(f"Scrape fallback failed for {url}: {exc}")
                if not markdown and description:
                    markdown = description

        fetched_at = utc_now_iso()
        digest = sha256_digest(markdown or description or url)
        claims = extract_key_claims(markdown or description, query, max_claims=max_claims_per_source)
        outbound_urls = extract_links_from_markdown(markdown)

        saved_snapshot: str | None = None
        if snap_path is not None:
            saved_snapshot = write_snapshot(
                snap_path,
                source_id=source_id,
                url=url,
                title=title,
                markdown=markdown or description,
                digest=digest,
                fetched_at=fetched_at,
            )

        indexed_sources.append(
            {
                "id": source_id,
                "url": url,
                "title": title,
                "description": description,
                "source_bucket": hit.source_bucket,
                "fetched_at": fetched_at,
                "sha256": digest,
                "char_count": len(markdown),
                "claims": claims,
                "outbound_urls": outbound_urls[:25],
                "snapshot_path": saved_snapshot,
            }
        )

    citation_graph = build_citation_graph(query.strip(), indexed_sources)
    total_claims = sum(len(s["claims"]) for s in indexed_sources)

    result: dict[str, Any] = {
        "query": query.strip(),
        "generated_at": generated_at,
        "sources": indexed_sources,
        "citation_graph": citation_graph,
        "stats": {
            "source_count": len(indexed_sources),
            "claim_count": total_claims,
            "edge_count": len(citation_graph["edges"]),
        },
        "warnings": warnings,
    }
    result["report_markdown"] = render_research_markdown(result)
    return result


def _score_doc_url(url: str, search_hint: str | None) -> tuple[int, int, str]:
    """Rank discovered URLs so documentation, guides, and API references come first."""
    parsed = urlparse(url)
    path = parsed.path.lower()
    score = 0
    if any(tok in path for tok in ("/docs", "/doc/", "/guide", "/api", "/reference", "/sdk", "/quickstart")):
        score += 3
    if search_hint and search_hint.lower() in path:
        score += 4
    if any(path.endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".svg", ".gif", ".ico", ".xml", ".zip")):
        score -= 10
    if any(tok in path for tok in ("/login", "/signup", "/pricing", "/privacy", "/terms", "/changelog")):
        score -= 2
    depth = len([seg for seg in path.split("/") if seg])
    return (-score, depth, url)


def crawl_docs_index(
    url: str,
    *,
    client: FirecrawlClient | None = None,
    search: str | None = None,
    max_pages: int = 8,
    include_subdomains: bool = False,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Map a docs site via Firecrawl Map + Scrape and build a compact knowledge pack for coding agents."""
    if not url or not url.strip():
        raise ValueError("url must be a non-empty string")

    fc = client or FirecrawlClient()
    root_url = url.strip()
    cap = max(1, min(int(max_pages), 25))
    generated_at = utc_now_iso()

    mapped = fc.map(
        root_url,
        search=search,
        limit=min(500, cap * 4),
        include_subdomains=include_subdomains,
    )

    candidate_urls = [item.url for item in mapped]
    if not candidate_urls:
        candidate_urls = [root_url]

    ranked_urls = sorted(dict.fromkeys(candidate_urls), key=lambda u: _score_doc_url(u, search))[:cap]

    pages: list[dict[str, Any]] = []
    warnings: list[str] = []
    bundle_sections: list[str] = [
        f"# Docs Knowledge Pack: {root_url}",
        "",
        f"- **Generated (UTC):** `{generated_at}`",
        f"- **Filter:** `{search or 'none'}`",
        "",
    ]

    for idx, page_url in enumerate(ranked_urls, start=1):
        try:
            doc = fc.scrape(page_url, formats=["markdown"], only_main_content=True)
        except FirecrawlError as exc:
            warnings.append(f"Failed to scrape {page_url}: {exc}")
            continue

        fetched_at = utc_now_iso()
        digest = sha256_digest(doc.markdown or doc.url)
        headings = extract_headings(doc.markdown)
        code_blocks = count_code_blocks(doc.markdown)
        approx_tokens = max(1, len(doc.markdown) // 4) if doc.markdown else 0

        page_record = {
            "id": f"D{idx}",
            "url": doc.url,
            "title": doc.title,
            "description": doc.description,
            "headings": headings,
            "code_block_count": code_blocks,
            "approx_tokens": approx_tokens,
            "sha256": digest,
            "fetched_at": fetched_at,
        }
        pages.append(page_record)

        excerpt = doc.markdown[:4000].strip()
        bundle_sections.extend(
            [
                f"## [{page_record['id']}] {doc.title}",
                f"- Source: {doc.url}",
                f"- Provenance: `{digest}`",
                "",
                excerpt,
                "",
                "---",
                "",
            ]
        )

    llms_context_md = "\n".join(bundle_sections)
    written_files: dict[str, str] = {}

    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        manifest_path = out_root / "index.json"
        context_path = out_root / "llms-context.md"
        manifest_payload = {
            "root_url": root_url,
            "search": search,
            "generated_at": generated_at,
            "discovered_url_count": len(mapped),
            "indexed_page_count": len(pages),
            "total_approx_tokens": sum(p["approx_tokens"] for p in pages),
            "pages": pages,
            "warnings": warnings,
        }
        manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
        context_path.write_text(llms_context_md, encoding="utf-8")
        written_files = {
            "manifest": str(manifest_path),
            "llms_context": str(context_path),
        }

    return {
        "root_url": root_url,
        "search": search,
        "generated_at": generated_at,
        "discovered_url_count": len(mapped),
        "indexed_page_count": len(pages),
        "total_approx_tokens": sum(p["approx_tokens"] for p in pages),
        "pages": pages,
        "written_files": written_files,
        "warnings": warnings,
        "llms_context_markdown": llms_context_md,
    }


def verify_url_claim(
    url: str,
    claim: str,
    *,
    client: FirecrawlClient | None = None,
    max_quotes: int = 3,
) -> dict[str, Any]:
    """Fetch a live URL via Firecrawl Scrape and verify whether it supports a specific claim."""
    if not url or not url.strip():
        raise ValueError("url must be a non-empty string")
    if not claim or not claim.strip():
        raise ValueError("claim must be a non-empty string")

    fc = client or FirecrawlClient()
    doc = fc.scrape(url.strip(), formats=["markdown"], only_main_content=True)
    fetched_at = utc_now_iso()
    digest = sha256_digest(doc.markdown or doc.url)
    evaluation = evaluate_claim_against_markdown(claim.strip(), doc.markdown, max_quotes=max_quotes)

    return {
        "url": doc.url,
        "title": doc.title,
        "claim": claim.strip(),
        "fetched_at": fetched_at,
        "sha256": digest,
        "verdict": evaluation["verdict"],
        "confidence": evaluation["confidence"],
        "matched_terms": evaluation["matched_terms"],
        "missing_terms": evaluation["missing_terms"],
        "evidence_quotes": evaluation["evidence_quotes"],
    }
