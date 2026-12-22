"""Tests for research_topic, crawl_docs_index, and verify_url_claim."""

from __future__ import annotations

import json
from pathlib import Path

from firecrawl_research_mcp.client import FirecrawlClient
from firecrawl_research_mcp.tools import crawl_docs_index, research_topic, verify_url_claim


def test_research_topic_fallback_scrape_snapshots_and_citation_graph(tmp_path: Path) -> None:
    calls: list[str] = []

    def fake_transport(method, url, headers, body, timeout):
        calls.append(url)
        if url.endswith("/search"):
            return 200, {
                "success": True,
                "data": {
                    "web": [
                        {
                            "url": "https://example.org/mcp-spec",
                            "title": "MCP Stdio Specification",
                            "markdown": (
                                "# MCP Transport\n\n"
                                "MCP servers communicate using newline-delimited JSON-RPC 2.0 messages over stdio. "
                                "See also https://example.org/firecrawl-v2 for live web extraction details."
                            ),
                        },
                        {
                            "url": "https://example.org/firecrawl-v2",
                            "title": "Firecrawl v2 Guide",
                            "description": "Short snippet only",
                            "markdown": "",
                        },
                    ]
                },
            }
        if url.endswith("/scrape"):
            assert body["url"] == "https://example.org/firecrawl-v2"
            return 200, {
                "success": True,
                "data": {
                    "markdown": (
                        "Firecrawl v2 provides /v2/search, /v2/map, and /v2/scrape endpoints for AI agents. "
                        "Deterministic SHA-256 digests allow reproducible citation auditing."
                    ),
                    "metadata": {
                        "title": "Firecrawl v2 Guide",
                        "sourceURL": "https://example.org/firecrawl-v2",
                    },
                },
            }
        raise AssertionError(f"Unexpected URL: {url}")

    client = FirecrawlClient(api_key="fc-test", transport=fake_transport)
    result = research_topic(
        "Firecrawl v2 MCP JSON-RPC provenance",
        client=client,
        limit=2,
        snapshot_dir=tmp_path / "snaps",
    )

    assert len(calls) == 2  # 1 search + 1 scrape fallback for second hit
    assert result["stats"]["source_count"] == 2
    assert result["stats"]["claim_count"] >= 2
    assert all(s["sha256"].startswith("sha256:") for s in result["sources"])

    # Verify snapshot files were persisted with YAML frontmatter.
    saved = list((tmp_path / "snaps").glob("*.md"))
    assert len(saved) == 2
    assert "sha256:" in saved[0].read_text(encoding="utf-8")

    # Verify cross-reference edge between S1 and S2 exists in citation graph.
    cross_edges = [e for e in result["citation_graph"]["edges"] if e["relation"] == "CROSS_REFERENCES"]
    assert cross_edges == [{"from": "S1", "to": "S2", "relation": "CROSS_REFERENCES"}]
    assert "## Provenance Manifest" in result["report_markdown"]


def test_crawl_docs_index_builds_pack_and_writes_files(tmp_path: Path) -> None:
    def fake_transport(method, url, headers, body, timeout):
        if url.endswith("/map"):
            return 200, {
                "success": True,
                "links": [
                    "https://docs.example.dev/pricing",
                    "https://docs.example.dev/docs/api/scrape",
                    "https://docs.example.dev/docs/quickstart",
                    "https://docs.example.dev/logo.png",
                ],
            }
        if url.endswith("/scrape"):
            target = body["url"]
            return 200, {
                "success": True,
                "data": {
                    "markdown": f"# Guide for {target}\n\n```python\nprint('hello')\n```\n\nUse POST /v2/scrape.",
                    "metadata": {"title": f"Docs: {target.split('/')[-1]}", "sourceURL": target},
                },
            }
        raise AssertionError(f"Unexpected URL: {url}")

    client = FirecrawlClient(api_key="fc-test", transport=fake_transport)
    out_dir = tmp_path / "pack"
    pack = crawl_docs_index(
        "https://docs.example.dev",
        client=client,
        search="scrape",
        max_pages=2,
        output_dir=out_dir,
    )

    assert pack["indexed_page_count"] == 2
    # Docs URLs must rank ahead of pricing & logo.png.
    indexed_urls = [p["url"] for p in pack["pages"]]
    assert indexed_urls[0] == "https://docs.example.dev/docs/api/scrape"
    assert "https://docs.example.dev/logo.png" not in indexed_urls
    assert pack["pages"][0]["code_block_count"] == 1

    manifest_file = out_dir / "index.json"
    context_file = out_dir / "llms-context.md"
    assert manifest_file.is_file()
    assert context_file.is_file()
    manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest_data["indexed_page_count"] == 2
    assert "Docs Knowledge Pack" in context_file.read_text(encoding="utf-8")


def test_verify_url_claim_supported_contradicted_and_insufficient() -> None:
    page_md = (
        "# Firecrawl v2 API\n\n"
        "Firecrawl v2 scrape returns clean markdown and strips navigation when onlyMainContent is true.\n\n"
        "The legacy github search category is deprecated and not supported in Firecrawl v2.\n"
    )

    def fake_transport(method, url, headers, body, timeout):
        return 200, {
            "success": True,
            "data": {
                "markdown": page_md,
                "metadata": {"title": "Firecrawl v2 API", "sourceURL": body["url"]},
            },
        }

    client = FirecrawlClient(api_key="fc-test", transport=fake_transport)

    supported = verify_url_claim(
        "https://docs.firecrawl.dev/v2",
        "Firecrawl v2 scrape returns clean markdown when onlyMainContent is true",
        client=client,
    )
    assert supported["verdict"] == "supported"
    assert supported["confidence"] >= 0.65
    assert supported["sha256"].startswith("sha256:")
    assert "clean markdown" in supported["evidence_quotes"][0]["quote"]

    contradicted = verify_url_claim(
        "https://docs.firecrawl.dev/v2",
        "The legacy github search category is supported in Firecrawl v2",
        client=client,
    )
    assert contradicted["verdict"] == "contradicted"
    assert contradicted["evidence_quotes"][0]["polarity_conflict"] is True

    unsupported = verify_url_claim(
        "https://docs.firecrawl.dev/v2",
        "Quantum superconducting qubits operate at 15 millikelvin inside dilution refrigerators",
        client=client,
    )
    assert unsupported["verdict"] == "insufficient_evidence"


def test_research_topic_papers_use_canonical_urls_without_redundant_scrape() -> None:
    calls: list[str] = []

    def fake_transport(method, url, headers, body, timeout):
        calls.append(url)
        if url.endswith("/search"):
            return 200, {
                "success": True,
                "data": {
                    "papers": [
                        {
                            "primaryId": "arxiv:2405.14831",
                            "title": "Scaling Monosemanticity",
                            "abstract": (
                                "Sparse autoencoders extract interpretable monosemantic features "
                                "from frontier transformer activations."
                            ),
                        },
                        {
                            "ids": ["doi:10.48550/arXiv.2406.01234"],
                            "title": "Citation Grounding for Agents",
                            "abstract": (
                                "Verifying claims against immutable SHA-256 snapshots reduces "
                                "hallucinated citations in agentic research pipelines."
                            ),
                        },
                    ]
                },
            }
        raise AssertionError(f"Unexpected redundant call: {url}")

    client = FirecrawlClient(api_key="fc-test", transport=fake_transport)
    result = research_topic(
        "sparse autoencoders citation grounding",
        client=client,
        limit=2,
        sources=["papers"],
    )

    assert len(calls) == 1
    assert calls[0].endswith("/search")
    assert [s["url"] for s in result["sources"]] == [
        "https://arxiv.org/abs/2405.14831",
        "https://doi.org/10.48550/arXiv.2406.01234",
    ]
    assert result["stats"]["claim_count"] >= 2


def test_research_topic_multi_source_preserves_web_and_paper_buckets() -> None:
    def fake_transport(method, url, headers, body, timeout):
        assert url.endswith("/search")
        return 200, {
            "success": True,
            "data": {
                "web": [
                    {
                        "url": "https://docs.firecrawl.dev/features/search",
                        "title": "Firecrawl Search Docs",
                        "markdown": (
                            "Firecrawl v2 search returns per-source buckets for web, news, and papers. "
                            "Each source bucket honors the configured limit independently."
                        ),
                    },
                    {
                        "url": "https://docs.firecrawl.dev/features/scrape",
                        "title": "Firecrawl Scrape Docs",
                        "markdown": (
                            "Firecrawl Scrape extracts clean main-content markdown for downstream coding agents. "
                            "Deterministic SHA-256 digests anchor provenance snapshots."
                        ),
                    },
                ],
                "papers": [
                    {
                        "ids": {"arxiv": ["2405.14831"]},
                        "title": "Scaling Monosemanticity",
                        "abstract": (
                            "Sparse autoencoders isolate interpretable features in frontier transformers "
                            "for mechanistic interpretability research."
                        ),
                    },
                    {
                        "ids": {"doi": ["10.48550/arXiv.2406.09999"]},
                        "title": "Verifiable Agent Citations",
                        "abstract": (
                            "Citation graphs backed by content hashes improve factual grounding "
                            "across multi-source research workflows."
                        ),
                    },
                ],
            },
        }

    client = FirecrawlClient(api_key="fc-test", transport=fake_transport)
    result = research_topic(
        "Firecrawl multi-source research grounding",
        client=client,
        limit=2,
        sources=["web", "papers"],
    )

    assert result["stats"]["source_count"] == 4
    buckets = [s["source_bucket"] for s in result["sources"]]
    assert buckets.count("web") == 2
    assert buckets.count("papers") == 2
    assert "https://arxiv.org/abs/2405.14831" in [s["url"] for s in result["sources"]]
    assert "https://doi.org/10.48550/arXiv.2406.09999" in [s["url"] for s in result["sources"]]


