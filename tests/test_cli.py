"""Tests for the firecrawl-research CLI."""

from __future__ import annotations

import json

import pytest

from firecrawl_research_mcp.cli import main
from firecrawl_research_mcp.client import FirecrawlClient


def _mock_cli_client() -> FirecrawlClient:
    def fake_transport(method, url, headers, body, timeout):
        if url.endswith("/search"):
            return 200, {
                "success": True,
                "web": [
                    {
                        "url": "https://example.com/rag",
                        "title": "Grounded RAG",
                        "markdown": "Grounded RAG pipelines verify claims against SHA-256 content snapshots.",
                    }
                ],
            }
        if url.endswith("/map"):
            return 200, {"success": True, "links": ["https://example.com/docs/intro"]}
        if url.endswith("/scrape"):
            return 200, {
                "success": True,
                "data": {
                    "markdown": "Grounded RAG pipelines verify claims against SHA-256 content snapshots.",
                    "metadata": {"title": "Grounded RAG", "sourceURL": body["url"]},
                },
            }
        raise AssertionError(f"Unexpected URL: {url}")

    return FirecrawlClient(api_key="fc-test", transport=fake_transport)


def test_cli_research_markdown_output(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["research", "Grounded RAG SHA-256", "--limit", "1"], client=_mock_cli_client())
    assert rc == 0
    out = capsys.readouterr().out
    assert "# Research Dossier: Grounded RAG SHA-256" in out
    assert "`S1`" in out


def test_cli_verify_json_output(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(
        ["verify", "https://example.com/rag", "Grounded RAG pipelines verify claims against SHA-256 snapshots"],
        client=_mock_cli_client(),
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "supported"


def test_cli_crawl_docs_json_output(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["crawl-docs", "https://example.com/docs", "--max-pages", "1"], client=_mock_cli_client())
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["indexed_page_count"] == 1


def test_cli_returns_nonzero_when_api_key_missing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    rc = main(["verify", "https://example.com", "Some claim"], client=FirecrawlClient(api_key=""))
    assert rc == 1
    assert "Missing FIRECRAWL_API_KEY" in capsys.readouterr().err
