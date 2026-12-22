"""Unit tests for FirecrawlClient (v2 & v1 payload normalization, auth, errors)."""

from __future__ import annotations

from typing import Any

import pytest

from firecrawl_research_mcp.client import FirecrawlClient, FirecrawlError


def test_missing_api_key_raises_helpful_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    client = FirecrawlClient(api_key="", transport=lambda *args: (200, {}))
    with pytest.raises(FirecrawlError, match="Missing FIRECRAWL_API_KEY"):
        client.scrape("https://example.com")


def test_scrape_sends_v2_payload_and_bearer_header() -> None:
    captured: list[dict[str, Any]] = []

    def fake_transport(method, url, headers, body, timeout):
        captured.append({"method": method, "url": url, "headers": headers, "body": body})
        return 200, {
            "success": True,
            "data": {
                "markdown": "# Firecrawl Docs\n\nClean markdown output for agents.",
                "metadata": {
                    "title": "Firecrawl Docs",
                    "description": "Official documentation",
                    "sourceURL": "https://docs.firecrawl.dev/features/scrape",
                    "statusCode": 200,
                },
            },
        }

    client = FirecrawlClient(api_key="fc-test-key", transport=fake_transport)
    doc = client.scrape("https://docs.firecrawl.dev/features/scrape")

    assert len(captured) == 1
    assert captured[0]["method"] == "POST"
    assert captured[0]["url"] == "https://api.firecrawl.dev/v2/scrape"
    assert captured[0]["headers"]["Authorization"] == "Bearer fc-test-key"
    assert captured[0]["body"] == {
        "url": "https://docs.firecrawl.dev/features/scrape",
        "formats": ["markdown"],
        "onlyMainContent": True,
    }
    assert doc.title == "Firecrawl Docs"
    assert doc.status_code == 200
    assert "Clean markdown output" in doc.markdown


def test_search_normalizes_v2_grouped_and_legacy_github_category() -> None:
    captured_body: dict[str, Any] = {}

    def fake_transport(method, url, headers, body, timeout):
        captured_body.update(body or {})
        return 200, {
            "success": True,
            "web": [
                {
                    "url": "https://docs.firecrawl.dev/features/search",
                    "title": "Search API",
                    "description": "Search and scrape in one call.",
                    "markdown": "Firecrawl Search combines web search with markdown extraction.",
                    "position": 1,
                }
            ],
            "developer": [
                {
                    "url": "https://github.com/mendableai/firecrawl",
                    "title": "Firecrawl Repository",
                    "description": "Turn websites into LLM-ready markdown.",
                }
            ],
            "papers": [
                {
                    "primaryId": "arxiv:2401.12345",
                    "title": "Graph Citation Verification",
                    "abstract": "Provenance hashing improves auditability of RAG pipelines.",
                }
            ],
        }

    client = FirecrawlClient(api_key="fc-test-key", transport=fake_transport)
    results = client.search("firecrawl", limit=5, categories=["github"])

    assert captured_body["categories"] == ["developer"]
    assert captured_body["scrapeOptions"]["formats"] == ["markdown"]
    assert len(results) == 3
    assert [r.source_bucket for r in results] == ["web", "developer", "papers"]
    assert results[2].url == "https://arxiv.org/abs/2401.12345"


def test_search_rejects_combining_developer_or_gov_with_other_categories() -> None:
    client = FirecrawlClient(api_key="fc-test-key", transport=lambda *args: (200, {"success": True}))

    with pytest.raises(ValueError, match="developer"):
        client.search("firecrawl", categories=["developer", "research"])

    with pytest.raises(ValueError, match="developer"):
        client.search("firecrawl", categories=["github", "research"])

    with pytest.raises(ValueError, match="gov"):
        client.search("firecrawl", categories=["gov", "pdf"])


def test_search_resolves_canonical_paper_urls_and_news_snippets() -> None:
    def fake_transport(method, url, headers, body, timeout):
        return 200, {
            "success": True,
            "data": {
                "papers": [
                    {
                        "paperId": "arxiv:2502.00001",
                        "title": "ArXiv Paper",
                        "abstract": "ArXiv abstract text.",
                    },
                    {
                        "ids": ["doi:10.1000/xyz123"],
                        "title": "DOI Paper",
                        "abstract": "DOI abstract text.",
                    },
                    {
                        "ids": {"arxiv": ["2105.05233"]},
                        "title": "List-Valued ArXiv Paper",
                        "abstract": "List-valued ResearchIdMap arxiv entry.",
                    },
                    {
                        "ids": {"pmid": ["39123456"]},
                        "title": "List-Valued PubMed Paper",
                        "abstract": "List-valued ResearchIdMap pmid entry.",
                    },
                    {
                        "ids": {"doi": "10.1000/str-fallback"},
                        "title": "String-Valued DOI Paper",
                        "abstract": "String-valued ResearchIdMap fallback.",
                    },
                    {
                        "primaryId": "pmcid:PMC1234567",
                        "title": "PMC Paper",
                        "abstract": "PMC abstract text.",
                    },
                    {
                        "primaryId": "web:https://openreview.net/forum?id=abc",
                        "title": "OpenReview Paper",
                        "abstract": "OpenReview abstract text.",
                    },
                    {
                        "paperId": "opaque-unprefixed-id",
                        "title": "Opaque Paper Without URL",
                        "abstract": "Should not fabricate semanticscholar.org URL.",
                    },
                ],
                "news": [
                    {
                        "url": "https://news.example.com/firecrawl-v2",
                        "title": "Firecrawl Launches v2 Search",
                        "snippet": "Firecrawl v2 adds structured developer and research paper search.",
                    }
                ],
            },
        }

    client = FirecrawlClient(api_key="fc-test-key", transport=fake_transport)
    results = client.search("firecrawl papers", sources=["papers", "news"])

    paper_urls = [r.url for r in results if r.source_bucket == "papers"]
    assert paper_urls == [
        "https://arxiv.org/abs/2502.00001",
        "https://doi.org/10.1000/xyz123",
        "https://arxiv.org/abs/2105.05233",
        "https://pubmed.ncbi.nlm.nih.gov/39123456/",
        "https://doi.org/10.1000/str-fallback",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC1234567/",
        "https://openreview.net/forum?id=abc",
    ]
    assert all("semanticscholar.org" not in u for u in paper_urls)

    news_items = [r for r in results if r.source_bucket == "news"]
    assert len(news_items) == 1
    assert news_items[0].description == "Firecrawl v2 adds structured developer and research paper search."


def test_search_normalizes_v1_flat_data_array() -> None:
    def fake_transport(method, url, headers, body, timeout):
        return 200, {
            "success": True,
            "data": [
                {
                    "url": "https://example.com/a",
                    "title": "Page A",
                    "markdown": "Body A",
                }
            ],
        }

    client = FirecrawlClient(api_key="fc-test-key", api_base="https://api.firecrawl.dev/v1", transport=fake_transport)
    results = client.search("example")
    assert len(results) == 1
    assert results[0].url == "https://example.com/a"
    assert results[0].source_bucket == "web"


def test_map_handles_string_and_object_links_with_dedup() -> None:
    def fake_transport(method, url, headers, body, timeout):
        assert url.endswith("/v2/map")
        return 200, {
            "success": True,
            "links": [
                "https://docs.firecrawl.dev/introduction",
                {"url": "https://docs.firecrawl.dev/features/scrape", "title": "Scrape"},
                "https://docs.firecrawl.dev/introduction",
            ],
        }

    client = FirecrawlClient(api_key="fc-test-key", transport=fake_transport)
    links = client.map("https://docs.firecrawl.dev", search="scrape")
    assert len(links) == 2
    assert links[0].url == "https://docs.firecrawl.dev/introduction"
    assert links[1].title == "Scrape"


def test_http_error_surfaces_status_and_code() -> None:
    def fake_transport(method, url, headers, body, timeout):
        return 401, {"success": False, "error": "Invalid API key", "code": "UNAUTHORIZED"}

    client = FirecrawlClient(api_key="fc-bad", max_retries=0, transport=fake_transport)
    with pytest.raises(FirecrawlError) as exc_info:
        client.scrape("https://example.com")
    assert exc_info.value.status_code == 401
    assert exc_info.value.code == "UNAUTHORIZED"


def test_http_408_retries_transient_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("firecrawl_research_mcp.client.time.sleep", lambda _: None)
    attempts = 0

    def fake_transport(method, url, headers, body, timeout):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return 408, {"success": False, "error": "Request timeout"}
        return 200, {
            "success": True,
            "data": {
                "markdown": "Recovered after 408 timeout.",
                "metadata": {"title": "Recovered", "sourceURL": body["url"]},
            },
        }

    client = FirecrawlClient(api_key="fc-test", max_retries=2, transport=fake_transport)
    doc = client.scrape("https://example.com/slow")
    assert attempts == 2
    assert doc.title == "Recovered"
