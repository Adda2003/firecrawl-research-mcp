"""Lightweight, zero-dependency HTTP client for the Firecrawl REST API (v2 & v1)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

DEFAULT_API_BASE = "https://api.firecrawl.dev/v2"
DEFAULT_TIMEOUT = 45.0

TransportFn = Callable[[str, str, dict[str, str], dict[str, Any] | None, float], tuple[int, dict[str, Any]]]


class FirecrawlError(RuntimeError):
    """Raised when a Firecrawl API call fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.payload = payload or {}


@dataclass(frozen=True)
class ScrapedDocument:
    """Normalized representation of a scraped page returned by Firecrawl."""

    url: str
    title: str
    markdown: str
    description: str = ""
    status_code: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchResultItem:
    """Normalized representation of a single Firecrawl search hit."""

    url: str
    title: str
    description: str = ""
    markdown: str = ""
    source_bucket: str = "web"
    position: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MapLink:
    """Normalized representation of a URL returned by Firecrawl Map."""

    url: str
    title: str = ""
    description: str = ""


def load_dotenv_file(env_path: Path | None = None) -> None:
    """Load simple KEY=VALUE pairs from a local .env file without overriding os.environ."""
    candidate = env_path or (Path.cwd() / ".env")
    if not candidate.is_file():
        return
    try:
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:
        return


def _default_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any] | None,
    timeout: float,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", resp.getcode())
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw.strip() else {}
            if not isinstance(parsed, dict):
                parsed = {"data": parsed}
            return int(status), parsed
    except urllib.error.HTTPError as exc:
        raw_err = exc.read().decode("utf-8", errors="replace")
        try:
            parsed_err = json.loads(raw_err) if raw_err.strip() else {}
        except json.JSONDecodeError:
            parsed_err = {"error": raw_err or str(exc)}
        if not isinstance(parsed_err, dict):
            parsed_err = {"error": str(parsed_err)}
        return int(exc.code), parsed_err
    except urllib.error.URLError as exc:
        raise FirecrawlError(f"Network error contacting Firecrawl API ({url}): {exc.reason}") from exc
    except TimeoutError as exc:
        raise FirecrawlError(f"Request to Firecrawl API ({url}) timed out after {timeout:.1f}s") from exc


class FirecrawlClient:
    """Minimal, reliable REST client for Firecrawl v2 (compatible with v1 responses)."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        api_base: str | None = None,
        timeout: float | None = None,
        max_retries: int = 2,
        transport: TransportFn | None = None,
    ) -> None:
        load_dotenv_file()
        self.api_key = (api_key if api_key is not None else os.environ.get("FIRECRAWL_API_KEY", "")).strip()
        self.api_base = (api_base or os.environ.get("FIRECRAWL_API_BASE") or DEFAULT_API_BASE).rstrip("/")
        env_timeout = os.environ.get("FIRECRAWL_TIMEOUT")
        self.timeout = float(timeout if timeout is not None else (env_timeout or DEFAULT_TIMEOUT))
        self.max_retries = max(0, int(max_retries))
        self._transport: TransportFn = transport or _default_transport

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "firecrawl-research-mcp/0.1.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request(self, method: str, endpoint: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.api_key:
            raise FirecrawlError(
                "Missing FIRECRAWL_API_KEY. Set it in your environment or .env file "
                "(get a key at https://www.firecrawl.dev/app/api-keys)."
            )
        url = f"{self.api_base}/{endpoint.lstrip('/')}"
        last_error: FirecrawlError | None = None

        for attempt in range(self.max_retries + 1):
            status, data = self._transport(method, url, self._headers(), payload, self.timeout)
            if 200 <= status < 300:
                if data.get("success") is False:
                    raise FirecrawlError(
                        str(data.get("error") or "Firecrawl returned success=false"),
                        status_code=status,
                        code=data.get("code"),
                        payload=data,
                    )
                return data

            err_msg = str(data.get("error") or data.get("message") or f"HTTP {status} from {endpoint}")
            last_error = FirecrawlError(
                err_msg,
                status_code=status,
                code=data.get("code"),
                payload=data,
            )
            # Retry transient timeout / rate-limit / server errors with short exponential backoff.
            if status in {408, 429, 500, 502, 503, 504} and attempt < self.max_retries:
                time.sleep(0.5 * (2**attempt))
                continue
            raise last_error

        assert last_error is not None
        raise last_error

    def scrape(
        self,
        url: str,
        *,
        formats: list[str] | None = None,
        only_main_content: bool = True,
        timeout_ms: int | None = None,
    ) -> ScrapedDocument:
        """POST /scrape — extract clean markdown and metadata from a single URL."""
        payload: dict[str, Any] = {
            "url": url,
            "formats": formats or ["markdown"],
            "onlyMainContent": only_main_content,
        }
        if timeout_ms is not None:
            payload["timeout"] = int(timeout_ms)

        response = self._request("POST", "/scrape", payload)
        data = response.get("data") if isinstance(response.get("data"), dict) else response
        metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}

        source_url = str(metadata.get("sourceURL") or data.get("url") or url)
        title = str(metadata.get("title") or data.get("title") or source_url).strip()
        description = str(metadata.get("description") or data.get("description") or "").strip()
        markdown = str(data.get("markdown") or data.get("content") or "").strip()
        status_code = metadata.get("statusCode")

        return ScrapedDocument(
            url=source_url,
            title=title,
            markdown=markdown,
            description=description,
            status_code=int(status_code) if isinstance(status_code, int) else None,
            metadata=metadata,
        )

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        sources: list[str] | None = None,
        categories: list[str] | None = None,
        scrape_markdown: bool = True,
        only_main_content: bool = True,
    ) -> list[SearchResultItem]:
        """POST /search — query Firecrawl Search (and optional Research/Developer indexes)."""
        payload: dict[str, Any] = {
            "query": query,
            "limit": max(1, min(int(limit), 20)),
        }
        if sources:
            payload["sources"] = list(sources)
        if categories:
            # Guard against legacy "github" category deprecated in Firecrawl v2.
            normalized_categories = list(
                dict.fromkeys("developer" if c == "github" else c for c in categories)
            )
            exclusive = [c for c in normalized_categories if c in {"developer", "gov"}]
            if exclusive and len(normalized_categories) > 1:
                raise ValueError(
                    f"Firecrawl v2 requires {exclusive[0]!r} to be passed alone in categories "
                    f"(cannot combine {normalized_categories})."
                )
            payload["categories"] = normalized_categories
        if scrape_markdown:
            payload["scrapeOptions"] = {
                "formats": ["markdown"],
                "onlyMainContent": only_main_content,
            }

        response = self._request("POST", "/search", payload)
        return self._normalize_search_response(response)

    def map(
        self,
        url: str,
        *,
        search: str | None = None,
        limit: int = 50,
        include_subdomains: bool = False,
        ignore_query_parameters: bool = True,
    ) -> list[MapLink]:
        """POST /map — rapidly discover URLs on a documentation or web domain."""
        payload: dict[str, Any] = {
            "url": url,
            "limit": max(1, min(int(limit), 5000)),
            "includeSubdomains": include_subdomains,
            "ignoreQueryParameters": ignore_query_parameters,
        }
        if search:
            payload["search"] = search

        response = self._request("POST", "/map", payload)
        raw_links = response.get("links")
        if raw_links is None and isinstance(response.get("data"), list):
            raw_links = response["data"]
        if not isinstance(raw_links, list):
            return []

        results: list[MapLink] = []
        seen: set[str] = set()
        for entry in raw_links:
            if isinstance(entry, str):
                link_url = entry.strip()
                title = ""
                description = ""
            elif isinstance(entry, dict):
                link_url = str(entry.get("url") or "").strip()
                title = str(entry.get("title") or "").strip()
                description = str(entry.get("description") or "").strip()
            else:
                continue
            if not link_url or link_url in seen:
                continue
            seen.add(link_url)
            results.append(MapLink(url=link_url, title=title, description=description))
        return results

    @staticmethod
    def _resolve_identifier_url(identifier: str) -> str:
        """Convert structured research paper identifiers into canonical public URLs."""
        raw = identifier.strip()
        if not raw:
            return ""
        lower = raw.lower()
        if lower.startswith(("http://", "https://")):
            return raw
        if lower.startswith("web:"):
            target = raw[4:].strip()
            return target if target.lower().startswith(("http://", "https://")) else f"https://{target}"
        if lower.startswith("arxiv:"):
            return f"https://arxiv.org/abs/{raw[6:].strip()}"
        if lower.startswith("doi:"):
            return f"https://doi.org/{raw[4:].strip()}"
        if lower.startswith("pmid:"):
            return f"https://pubmed.ncbi.nlm.nih.gov/{raw[5:].strip()}/"
        if lower.startswith("pmcid:"):
            return f"https://pmc.ncbi.nlm.nih.gov/articles/{raw[6:].strip()}/"
        return ""

    @classmethod
    def _resolve_entry_url(cls, entry: dict[str, Any]) -> str:
        """Resolve canonical URL from direct url/link fields or ResearchPaperResult identifiers."""
        for key in ("url", "link"):
            val = entry.get(key)
            if isinstance(val, str) and val.strip():
                resolved = cls._resolve_identifier_url(val)
                if resolved:
                    return resolved

        for key in ("primaryId", "paperId"):
            val = entry.get(key)
            if isinstance(val, str) and val.strip():
                resolved = cls._resolve_identifier_url(val)
                if resolved:
                    return resolved

        ids_field = entry.get("ids")
        if isinstance(ids_field, list):
            for item in ids_field:
                if isinstance(item, str):
                    resolved = cls._resolve_identifier_url(item)
                    if resolved:
                        return resolved
        elif isinstance(ids_field, dict):
            for prefix in ("arxiv", "doi", "pmid", "pmcid", "web"):
                raw_val = ids_field.get(prefix)
                candidates = raw_val if isinstance(raw_val, (list, tuple)) else [raw_val]
                for item in candidates:
                    if not isinstance(item, str) or not item.strip():
                        continue
                    cleaned = item.strip()
                    prefixed = cleaned if cleaned.lower().startswith(f"{prefix}:") else f"{prefix}:{cleaned}"
                    resolved = cls._resolve_identifier_url(prefixed)
                    if resolved:
                        return resolved

        return ""

    @classmethod
    def _normalize_search_response(cls, response: dict[str, Any]) -> list[SearchResultItem]:
        """Handle both Firecrawl v2 grouped search responses and v1 flat data lists."""
        items: list[SearchResultItem] = []
        seen_urls: set[str] = set()

        def _append_bucket(bucket_name: str, entries: Any) -> None:
            if not isinstance(entries, list):
                return
            for idx, entry in enumerate(entries, start=1):
                if not isinstance(entry, dict):
                    continue
                url = cls._resolve_entry_url(entry)
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                title = str(entry.get("title") or url).strip()
                description = str(
                    entry.get("description") or entry.get("snippet") or entry.get("abstract") or ""
                ).strip()
                markdown = str(entry.get("markdown") or entry.get("content") or "").strip()
                position = entry.get("position")
                metadata = {
                    k: v
                    for k, v in entry.items()
                    if k not in {"url", "title", "description", "snippet", "abstract", "markdown", "content", "position"}
                }
                items.append(
                    SearchResultItem(
                        url=url,
                        title=title,
                        description=description,
                        markdown=markdown,
                        source_bucket=bucket_name,
                        position=int(position) if isinstance(position, int) else idx,
                        metadata=metadata,
                    )
                )

        data_field = response.get("data")
        if isinstance(data_field, list):
            _append_bucket("web", data_field)
        elif isinstance(data_field, dict):
            for bucket in ("web", "developer", "papers", "news"):
                if bucket in data_field:
                    _append_bucket(bucket, data_field[bucket])

        # v2 responses may also place source buckets directly at the root level.
        for bucket in ("web", "developer", "papers", "news"):
            if bucket in response:
                _append_bucket(bucket, response[bucket])

        return items
