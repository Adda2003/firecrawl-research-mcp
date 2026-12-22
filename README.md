# firecrawl-research-mcp

**Verifiable Firecrawl MCP Server & CLI for AI Research and Coding Agents.**

Turn live web pages, documentation sites, and research sources into **SHA-256 provenance snapshots**, **structured citation graphs**, **compact agent docs packs**, and **verbatim claim verifications** — powered by the Firecrawl v2 REST API (`/v2/search`, `/v2/map`, `/v2/scrape`) with **zero external runtime dependencies**.

---

## Architecture

```text
+-------------------------------------------------------------------+
|         AI Coding / Research Agent (Claude, Cursor, CLI)          |
+----------------------------------+--------------------------------+
                                   |
           JSON-RPC 2.0 (stdio MCP)|  or  `firecrawl-research` CLI
                                   v
+-------------------------------------------------------------------+
|                     firecrawl-research-mcp                        |
|  +------------------+  +-------------------+  +----------------+  |
|  |  research_topic  |  |  crawl_docs_index |  |verify_url_claim|  |
|  |  Search + Scrape |  |   Map + Scrape    |  |  Live Scrape   |  |
|  +--------+---------+  +---------+---------+  +-------+--------+  |
|           |                      |                    |           |
|           v                      v                    v           |
|  +-------------------------------------------------------------+  |
|  |    Provenance & Verification Engine (provenance.py)         |  |
|  |  - SHA-256 content digests & deterministic local snapshots  |  |
|  |  - Claim extraction + cross-reference citation graph (JSON) |  |
|  |  - Multi-signal verbatim quote & polarity claim verifier    |  |
|  +------------------------------+------------------------------+  |
+---------------------------------|---------------------------------+
                                  | HTTPS (Bearer FIRECRAWL_API_KEY)
                                  v
+-------------------------------------------------------------------+
|          Firecrawl REST API (https://api.firecrawl.dev/v2)        |
|        POST /v2/search   |   POST /v2/map   |   POST /v2/scrape   |
+-------------------------------------------------------------------+
```

---

## Exposed Tools (MCP + CLI)

| Tool | Firecrawl Endpoints | What It Produces |
| :--- | :--- | :--- |
| `research_topic` | `POST /v2/search` (+ `POST /v2/scrape` fallback) | Grounded claims with inline `[S1]` citations, a JSON citation graph (`nodes`/`edges`), and optional SHA-256 markdown snapshots |
| `crawl_docs_index` | `POST /v2/map` + `POST /v2/scrape` | Ranked docs index (`index.json`) + compact `llms-context.md` knowledge pack with heading outlines, code counts, and token estimates |
| `verify_url_claim` | `POST /v2/scrape` | Claim verdict (`supported`, `partially_supported`, `contradicted`, `insufficient_evidence`), confidence score, verbatim evidence quotes, and SHA-256 page digest |

---

## 3-Step Quickstart

### 1. Install (Python 3.10+, zero runtime dependencies)
```bash
git clone https://github.com/Adda2003/firecrawl-research-mcp.git
cd firecrawl-research-mcp
pip install -e ".[dev]"
```

### 2. Configure your Firecrawl API key
```bash
cp .env.example .env
# Add your key from https://www.firecrawl.dev/app/api-keys
export FIRECRAWL_API_KEY="fc-your-api-key-here"
```

### 3. Run via CLI or plug into your MCP client
```bash
# Research a topic and generate a Markdown citation dossier + SHA-256 snapshots
firecrawl-research research "Firecrawl v2 search developer index" --limit 3 --snapshot-dir ./snapshots

# Build a compact local docs pack for a coding agent
firecrawl-research crawl-docs https://docs.firecrawl.dev --search "search" --max-pages 5 --output-dir ./docs_pack

# Verify a specific claim against a live URL
firecrawl-research verify https://docs.firecrawl.dev/features/scrape "Firecrawl scrape returns clean markdown"
```

#### Claude Desktop / Cursor MCP Config
```json
{
  "mcpServers": {
    "firecrawl-research": {
      "command": "firecrawl-research-mcp",
      "env": {
        "FIRECRAWL_API_KEY": "fc-your-api-key-here"
      }
    }
  }
}
```

---

## Sample Output

### `verify_url_claim`
*(Verbatim output from `evaluate_claim_against_markdown` + `sha256_digest` on the sample markdown quote.)*
```json
{
  "url": "https://docs.firecrawl.dev/features/scrape",
  "title": "Scrape | Firecrawl",
  "claim": "Firecrawl v2 scrape returns clean markdown with onlyMainContent enabled",
  "fetched_at": "2026-06-01T10:15:00Z",
  "sha256": "sha256:5d25f2fc85e09e57b2f404b127a11b994b7583f75722c625b9f9ec2ca94ccdc1",
  "verdict": "supported",
  "confidence": 0.9,
  "matched_terms": ["clean", "enabled", "firecrawl", "markdown", "onlymaincontent", "returns", "scrape", "v2"],
  "missing_terms": [],
  "evidence_quotes": [
    {
      "quote": "Firecrawl v2 scrape returns clean markdown and strips navigation boilerplate when onlyMainContent is enabled.",
      "score": 0.871,
      "matched_terms": ["clean", "enabled", "firecrawl", "markdown", "onlymaincontent", "returns", "scrape", "v2"],
      "polarity_conflict": false
    }
  ]
}
```

### `research_topic` (Markdown Dossier)
```markdown
# Research Dossier: Mechanistic interpretability sparse autoencoders

- **Generated (UTC):** `2026-06-01T10:20:00Z`
- **Sources Indexed:** `2`
- **Claims Extracted:** `2`

## Grounded Claims

- Sparse autoencoders decompose polysemantic transformer activations into monosemantic features. [S1]
- Scaling dictionary size improves feature interpretability across frontier language models. [S2]

## Provenance Manifest

| ID | Title | Bucket | SHA-256 Digest | URL |
| :--- | :--- | :--- | :--- | :--- |
| `S1` | Towards Monosemanticity | `papers` | `sha256:4a1e8f0c2b91...` | https://example.org/sae-paper |
| `S2` | Scaling Monosemanticity | `web` | `sha256:7d3c2b1a8e44...` | https://example.org/scaling-sae |
```

---

## Running Tests

All unit and MCP integration tests run offline using mocked Firecrawl HTTP transports (no API key required):

```bash
pytest -v
```

---

## License

MIT — built by [Adarsh Kumar](https://github.com/Adda2003).
