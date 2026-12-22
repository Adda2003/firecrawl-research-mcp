"""Zero-dependency JSON-RPC 2.0 stdio MCP server for firecrawl-research-mcp."""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from . import __version__
from .client import FirecrawlClient, FirecrawlError
from .tools import crawl_docs_index, research_topic, verify_url_claim

PROTOCOL_VERSION = "2024-11-05"

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "research_topic",
        "description": (
            "Search and scrape live web/developer/research sources via Firecrawl, extract grounded claims "
            "with SHA-256 provenance snapshots, and return a structured Markdown/JSON citation graph."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Research topic or technical question to investigate."},
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "default": 5,
                    "description": "Maximum number of live sources to fetch and index.",
                },
                "categories": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["research", "developer", "pdf", "gov"]},
                    "description": (
                        "Optional Firecrawl v2 search categories "
                        "(use ['developer'] or ['gov'] alone, or ['research', 'pdf'])."
                    ),
                },
                "sources": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["web", "papers", "news"]},
                    "description": "Optional Firecrawl v2 search sources.",
                },
                "output_format": {
                    "type": "string",
                    "enum": ["markdown", "json"],
                    "default": "markdown",
                    "description": "Return a concise citation-backed Markdown dossier or full JSON graph payload.",
                },
                "snapshot_dir": {
                    "type": "string",
                    "description": "Optional local directory to persist SHA-256 markdown snapshots.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "crawl_docs_index",
        "description": (
            "Use Firecrawl Map + Scrape to discover documentation pages and assemble a compact local "
            "knowledge pack (index.json + llms-context.md) with SHA-256 digests for coding agents."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Root documentation URL to map and index."},
                "search": {"type": "string", "description": "Optional keyword filter to prioritize specific docs paths."},
                "max_pages": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 25,
                    "default": 8,
                    "description": "Maximum number of documentation pages to scrape into the pack.",
                },
                "include_subdomains": {
                    "type": "boolean",
                    "default": False,
                    "description": "Whether Firecrawl Map should include subdomains.",
                },
                "output_dir": {
                    "type": "string",
                    "description": "Optional directory where index.json and llms-context.md will be written.",
                },
            },
            "required": ["url"],
        },
    },
    {
        "name": "verify_url_claim",
        "description": (
            "Scrape a live URL via Firecrawl and verify whether a specific factual claim is supported, "
            "partially supported, contradicted, or unsupported — returning verbatim quotes and a SHA-256 digest."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Live URL to fetch and audit."},
                "claim": {"type": "string", "description": "Specific factual statement to verify against the page."},
                "max_quotes": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "default": 3,
                    "description": "Maximum number of verbatim evidence quotes to return.",
                },
            },
            "required": ["url", "claim"],
        },
    },
]


class FirecrawlMCPServer:
    """Minimal, spec-compliant JSON-RPC 2.0 MCP server over stdio."""

    def __init__(self, client: FirecrawlClient | None = None) -> None:
        self._client = client

    def _get_client(self) -> FirecrawlClient:
        if self._client is None:
            self._client = FirecrawlClient()
        return self._client

    def handle_request(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request object and return a response (or None for notifications)."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return self._error(message.get("id") if isinstance(message, dict) else None, -32600, "Invalid JSON-RPC 2.0 request")

        req_id = message.get("id")
        method = message.get("method")
        params = message.get("params") if isinstance(message.get("params"), dict) else {}

        if not isinstance(method, str):
            return self._error(req_id, -32600, "Missing or invalid method")

        # Notifications have no 'id' and expect no response.
        if req_id is None:
            return None

        if method == "initialize":
            client_version = params.get("protocolVersion")
            return self._result(
                req_id,
                {
                    "protocolVersion": client_version if isinstance(client_version, str) else PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": "firecrawl-research-mcp",
                        "version": __version__,
                    },
                },
            )

        if method == "ping":
            return self._result(req_id, {})

        if method == "tools/list":
            return self._result(req_id, {"tools": TOOL_DEFINITIONS})

        if method == "tools/call":
            return self._handle_tool_call(req_id, params)

        return self._error(req_id, -32601, f"Method not found: {method}")

    def _handle_tool_call(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        tool_name = params.get("name")
        arguments = params.get("arguments")
        if not isinstance(tool_name, str):
            return self._error(req_id, -32602, "tools/call requires string 'name'")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return self._error(req_id, -32602, "tools/call 'arguments' must be an object")

        try:
            client = self._get_client()
            if tool_name == "research_topic":
                output_format = str(arguments.get("output_format") or "markdown").lower()
                result = research_topic(
                    query=str(arguments.get("query", "")),
                    client=client,
                    limit=int(arguments.get("limit", 5)),
                    categories=arguments.get("categories"),
                    sources=arguments.get("sources"),
                    snapshot_dir=arguments.get("snapshot_dir"),
                )
                text = result["report_markdown"] if output_format == "markdown" else json.dumps(result, indent=2)
                return self._tool_success(req_id, text)

            if tool_name == "crawl_docs_index":
                result = crawl_docs_index(
                    url=str(arguments.get("url", "")),
                    client=client,
                    search=arguments.get("search"),
                    max_pages=int(arguments.get("max_pages", 8)),
                    include_subdomains=bool(arguments.get("include_subdomains", False)),
                    output_dir=arguments.get("output_dir"),
                )
                compact = {k: v for k, v in result.items() if k != "llms_context_markdown"}
                return self._tool_success(req_id, json.dumps(compact, indent=2))

            if tool_name == "verify_url_claim":
                result = verify_url_claim(
                    url=str(arguments.get("url", "")),
                    claim=str(arguments.get("claim", "")),
                    client=client,
                    max_quotes=int(arguments.get("max_quotes", 3)),
                )
                return self._tool_success(req_id, json.dumps(result, indent=2))

            return self._error(req_id, -32602, f"Unknown tool: {tool_name}")

        except (ValueError, TypeError, FirecrawlError) as exc:
            return self._result(
                req_id,
                {
                    "content": [{"type": "text", "text": f"Error executing {tool_name}: {exc}"}],
                    "isError": True,
                },
            )

    @staticmethod
    def _result(req_id: Any, payload: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": payload}

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    @staticmethod
    def _tool_success(req_id: Any, text: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": text}],
                "isError": False,
            },
        }

    def serve_stdio(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
        """Run the stdio JSON-RPC loop (supports newline-delimited JSON and Content-Length framing)."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout

        while True:
            line = in_stream.readline()
            if not line:
                break
            stripped = line.strip()
            if not stripped:
                continue

            use_content_length = False
            if stripped.lower().startswith("content-length:"):
                use_content_length = True
                try:
                    length = int(stripped.split(":", 1)[1].strip())
                except ValueError:
                    continue
                # Consume remaining headers until blank line.
                while True:
                    hdr = in_stream.readline()
                    if not hdr or hdr.strip() == "":
                        break
                raw_payload = self._read_utf8_bytes(in_stream, length)
            else:
                raw_payload = stripped

            try:
                message = json.loads(raw_payload)
            except json.JSONDecodeError:
                err = self._error(None, -32700, "Parse error: invalid JSON")
                self._write_message(out_stream, err, use_content_length=use_content_length)
                continue

            response = self.handle_request(message)
            if response is not None:
                self._write_message(out_stream, response, use_content_length=use_content_length)

    @staticmethod
    def _read_utf8_bytes(in_stream: TextIO, byte_length: int) -> str:
        """Read characters until `byte_length` UTF-8 bytes are consumed (buffer-safe on TextIO)."""
        chunks: list[str] = []
        remaining = max(0, int(byte_length))
        while remaining > 0:
            ch = in_stream.read(1)
            if not ch:
                break
            chunks.append(ch)
            remaining -= len(ch.encode("utf-8"))
        return "".join(chunks)

    @staticmethod
    def _write_message(out_stream: TextIO, payload: dict[str, Any], *, use_content_length: bool) -> None:
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        if use_content_length:
            byte_len = len(encoded.encode("utf-8"))
            out_stream.write(f"Content-Length: {byte_len}\r\n\r\n{encoded}")
        else:
            out_stream.write(encoded + "\n")
        out_stream.flush()


def main() -> int:
    """Entry point for `firecrawl-research-mcp`."""
    server = FirecrawlMCPServer()
    server.serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
