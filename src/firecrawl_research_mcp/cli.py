"""Command-line interface (`firecrawl-research`) for Firecrawl research, docs indexing, and claim verification."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from . import __version__
from .client import FirecrawlClient, FirecrawlError
from .mcp_server import FirecrawlMCPServer
from .tools import crawl_docs_index, research_topic, verify_url_claim


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="firecrawl-research",
        description="Verifiable Firecrawl research CLI & MCP server for AI agents.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    # 1. research
    p_research = sub.add_parser("research", help="Search + scrape a topic and emit a citation graph.")
    p_research.add_argument("query", help="Research query or technical topic.")
    p_research.add_argument("--limit", type=int, default=5, help="Maximum sources to fetch (default: 5).")
    p_research.add_argument(
        "--category",
        action="append",
        dest="categories",
        choices=["research", "developer", "pdf", "gov"],
        help="Optional Firecrawl v2 search category (repeatable; 'developer' and 'gov' must be used alone).",
    )
    p_research.add_argument(
        "--source",
        action="append",
        dest="sources",
        choices=["web", "papers", "news"],
        help="Optional Firecrawl v2 search source (repeatable).",
    )
    p_research.add_argument(
        "--format",
        choices=["markdown", "json"],
        default="markdown",
        help="Output format (default: markdown).",
    )
    p_research.add_argument("--snapshot-dir", help="Optional directory to save SHA-256 source snapshots.")

    # 2. crawl-docs
    p_docs = sub.add_parser("crawl-docs", help="Map + scrape a docs site into a compact agent knowledge pack.")
    p_docs.add_argument("url", help="Root documentation URL.")
    p_docs.add_argument("--search", help="Optional keyword filter for Firecrawl Map.")
    p_docs.add_argument("--max-pages", type=int, default=8, help="Max docs pages to scrape (default: 8).")
    p_docs.add_argument("--include-subdomains", action="store_true", help="Include subdomains when mapping.")
    p_docs.add_argument("--output-dir", help="Write index.json and llms-context.md to this directory.")
    p_docs.add_argument(
        "--format",
        choices=["json", "markdown"],
        default="json",
        help="Stdout format: json manifest or llms-context markdown (default: json).",
    )

    # 3. verify
    p_verify = sub.add_parser("verify", help="Verify a factual claim against a live URL with verbatim quotes.")
    p_verify.add_argument("url", help="Live URL to scrape and check.")
    p_verify.add_argument("claim", help="Factual claim to verify.")
    p_verify.add_argument("--max-quotes", type=int, default=3, help="Max verbatim quotes to return (default: 3).")

    # 4. serve (stdio MCP server)
    sub.add_parser("serve", help="Start the JSON-RPC 2.0 stdio MCP server.")

    return parser


def main(argv: Sequence[str] | None = None, *, client: FirecrawlClient | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        FirecrawlMCPServer(client=client).serve_stdio()
        return 0

    try:
        fc = client or FirecrawlClient()
        if args.command == "research":
            res = research_topic(
                query=args.query,
                client=fc,
                limit=args.limit,
                categories=args.categories,
                sources=args.sources,
                snapshot_dir=args.snapshot_dir,
            )
            if args.format == "markdown":
                sys.stdout.write(res["report_markdown"])
            else:
                sys.stdout.write(json.dumps(res, indent=2) + "\n")
            return 0

        if args.command == "crawl-docs":
            res = crawl_docs_index(
                url=args.url,
                client=fc,
                search=args.search,
                max_pages=args.max_pages,
                include_subdomains=args.include_subdomains,
                output_dir=args.output_dir,
            )
            if args.format == "markdown":
                sys.stdout.write(res["llms_context_markdown"])
            else:
                compact = {k: v for k, v in res.items() if k != "llms_context_markdown"}
                sys.stdout.write(json.dumps(compact, indent=2) + "\n")
            return 0

        if args.command == "verify":
            res = verify_url_claim(
                url=args.url,
                claim=args.claim,
                client=fc,
                max_quotes=args.max_quotes,
            )
            sys.stdout.write(json.dumps(res, indent=2) + "\n")
            return 0

    except (ValueError, FirecrawlError) as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
