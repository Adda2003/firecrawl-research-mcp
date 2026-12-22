"""Integration tests for the JSON-RPC 2.0 stdio MCP server."""

from __future__ import annotations

import io
import json

from firecrawl_research_mcp.client import FirecrawlClient
from firecrawl_research_mcp.mcp_server import FirecrawlMCPServer


def _make_mock_client() -> FirecrawlClient:
    def fake_transport(method, url, headers, body, timeout):
        if url.endswith("/search"):
            return 200, {
                "success": True,
                "web": [
                    {
                        "url": "https://docs.firecrawl.dev/features/search",
                        "title": "Firecrawl Search",
                        "markdown": "Firecrawl Search returns clean markdown directly for AI research agents.",
                    }
                ],
            }
        if url.endswith("/map"):
            return 200, {"success": True, "links": ["https://docs.firecrawl.dev/quickstart"]}
        if url.endswith("/scrape"):
            return 200, {
                "success": True,
                "data": {
                    "markdown": "Firecrawl MCP exposes verifiable tools over JSON-RPC stdio with zero external dependencies.",
                    "metadata": {"title": "Quickstart", "sourceURL": body["url"]},
                },
            }
        raise AssertionError(f"Unexpected endpoint: {url}")

    return FirecrawlClient(api_key="fc-test", transport=fake_transport)


def test_mcp_stdio_lifecycle_and_all_tools() -> None:
    server = FirecrawlMCPServer(client=_make_mock_client())
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "research_topic", "arguments": {"query": "Firecrawl Search", "limit": 1}},
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "crawl_docs_index", "arguments": {"url": "https://docs.firecrawl.dev", "max_pages": 1}},
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "verify_url_claim",
                "arguments": {
                    "url": "https://docs.firecrawl.dev/quickstart",
                    "claim": "Firecrawl MCP exposes verifiable tools over JSON-RPC stdio",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "nonexistent_tool", "arguments": {}},
        },
    ]

    stdin = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
    stdout = io.StringIO()
    server.serve_stdio(stdin=stdin, stdout=stdout)

    responses = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
    # Notification produces no response -> 7 responses for 8 messages.
    assert len(responses) == 7

    assert responses[0]["id"] == 1
    assert responses[0]["result"]["serverInfo"]["name"] == "firecrawl-research-mcp"

    assert responses[1] == {"jsonrpc": "2.0", "id": 2, "result": {}}

    tool_names = [t["name"] for t in responses[2]["result"]["tools"]]
    assert tool_names == ["research_topic", "crawl_docs_index", "verify_url_claim"]

    assert responses[3]["result"]["isError"] is False
    assert "# Research Dossier: Firecrawl Search" in responses[3]["result"]["content"][0]["text"]

    docs_payload = json.loads(responses[4]["result"]["content"][0]["text"])
    assert docs_payload["indexed_page_count"] == 1

    verify_payload = json.loads(responses[5]["result"]["content"][0]["text"])
    assert verify_payload["verdict"] == "supported"

    assert responses[6]["error"]["code"] == -32602


def test_mcp_supports_content_length_framing() -> None:
    server = FirecrawlMCPServer(client=_make_mock_client())
    # Include multi-byte UTF-8 characters (em-dash + accented letter) to verify byte-accurate framing.
    body1 = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {"name": "research_topic", "arguments": {"query": "Firecrawl — café", "limit": 1}},
        },
        ensure_ascii=False,
    )
    body2 = json.dumps({"jsonrpc": "2.0", "id": 100, "method": "ping"})
    framed = (
        f"Content-Length: {len(body1.encode('utf-8'))}\r\n\r\n{body1}"
        f"Content-Length: {len(body2.encode('utf-8'))}\r\n\r\n{body2}"
    )

    stdout = io.StringIO()
    server.serve_stdio(stdin=io.StringIO(framed), stdout=stdout)
    raw_out = stdout.getvalue()
    assert raw_out.count("Content-Length:") == 2
    parts = [p for p in raw_out.split("Content-Length:") if p.strip()]
    first_payload = json.loads(parts[0].split("\r\n\r\n", 1)[1])
    second_payload = json.loads(parts[1].split("\r\n\r\n", 1)[1])
    assert first_payload["id"] == 99
    assert first_payload["result"]["isError"] is False
    assert second_payload == {"jsonrpc": "2.0", "id": 100, "result": {}}
