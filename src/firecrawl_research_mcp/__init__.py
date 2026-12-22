"""firecrawl-research-mcp: Verifiable Firecrawl MCP server & CLI for AI agents."""

from .client import FirecrawlClient, FirecrawlError
from .tools import crawl_docs_index, research_topic, verify_url_claim

__all__ = [
    "FirecrawlClient",
    "FirecrawlError",
    "research_topic",
    "crawl_docs_index",
    "verify_url_claim",
    "__version__",
]

__version__ = "0.1.0"
