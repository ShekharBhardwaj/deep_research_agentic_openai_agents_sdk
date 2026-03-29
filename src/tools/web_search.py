from __future__ import annotations

import json
import re
from dataclasses import dataclass
from html import unescape
from urllib.parse import parse_qs, quote_plus, unquote, urlparse
from urllib.request import Request, urlopen

# TODO STEP 1: Normalize HTTP/user-agent behavior for search/fetch calls.
# TODO STEP 2: Run query search and parse normalized title/url/snippet results.
# TODO STEP 3: Provide deterministic fallback payloads on network/parser errors.
# TODO STEP 4: Fetch raw page text and normalize HTML/JSON into plain text.
# TODO STEP 5: Keep output compact and safe for downstream evidence synthesis.


USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/123.0.0.0 Safari/537.36"
)


@dataclass
class WebSearchResult:
    title: str
    url: str
    snippet: str

    def to_dict(self) -> dict[str, str]:
        return {"title": self.title, "url": self.url, "snippet": self.snippet}


def _strip_html(text: str) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", text)
    cleaned = unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _normalize_ddg_url(raw_url: str) -> str:
    """
    DuckDuckGo HTML can return redirect URLs like:
    /l/?kh=-1&uddg=https%3A%2F%2Fexample.com
    Convert those into direct destination URLs.
    """
    url = unescape(raw_url).strip()
    parsed = urlparse(url)
    if parsed.path.startswith("/l/") and parsed.query:
        query = parse_qs(parsed.query)
        uddg = query.get("uddg", [])
        if uddg and uddg[0]:
            return unquote(uddg[0])
    return url


def _search_web_html(query: str, max_results: int) -> list[WebSearchResult]:
    safe_query = quote_plus(query[:220])
    request = Request(
        url=f"https://duckduckgo.com/html/?q={safe_query}",
        headers={"User-Agent": USER_AGENT},
    )
    with urlopen(request, timeout=15) as response:
        html = response.read().decode("utf-8", errors="ignore")

    results: list[WebSearchResult] = []
    # DDG markup varies over time. Parse flexibly:
    # - result links usually have class result__a
    # - snippets usually contain class result__snippet on <a> or <span>
    pattern = re.compile(
        r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="(?P<url>[^"]+)"[^>]*>(?P<title>.*?)</a>.*?'
        r'<[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(?P<snippet>.*?)</[^>]+>',
        re.DOTALL,
    )
    for match in pattern.finditer(html):
        if len(results) >= max_results:
            break
        url = _normalize_ddg_url(match.group("url"))
        parsed = urlparse(url)
        if not parsed.scheme.startswith("http"):
            continue
        title = _strip_html(match.group("title"))
        snippet = _strip_html(match.group("snippet"))
        if not title or not url:
            continue
        results.append(WebSearchResult(title=title, url=url, snippet=snippet))
    return results


def _search_web_instant_answer(query: str, max_results: int) -> list[WebSearchResult]:
    safe_query = quote_plus(query[:220])
    request = Request(
        url=f"https://api.duckduckgo.com/?q={safe_query}&format=json&no_redirect=1&no_html=1",
        headers={"User-Agent": USER_AGENT},
    )
    with urlopen(request, timeout=15) as response:
        payload = json.loads(response.read().decode("utf-8", errors="ignore"))

    results: list[WebSearchResult] = []
    abstract_url = payload.get("AbstractURL", "")
    abstract_text = payload.get("AbstractText", "")
    abstract_source = payload.get("AbstractSource", "DuckDuckGo")
    if abstract_url and abstract_text:
        results.append(
            WebSearchResult(
                title=f"{abstract_source} summary",
                url=abstract_url,
                snippet=abstract_text,
            )
        )

    for topic in payload.get("RelatedTopics", []):
        if len(results) >= max_results:
            break
        if "FirstURL" in topic and "Text" in topic:
            results.append(
                WebSearchResult(
                    title=topic["Text"][:120],
                    url=topic["FirstURL"],
                    snippet=topic["Text"],
                )
            )
            continue
        for nested in topic.get("Topics", []):
            if len(results) >= max_results:
                break
            if "FirstURL" in nested and "Text" in nested:
                results.append(
                    WebSearchResult(
                        title=nested["Text"][:120],
                        url=nested["FirstURL"],
                        snippet=nested["Text"],
                    )
                )
    return results


def _search_web_wikipedia(query: str, max_results: int) -> list[WebSearchResult]:
    safe_query = quote_plus(query[:220])
    request = Request(
        url=(
            "https://en.wikipedia.org/w/api.php"
            f"?action=opensearch&search={safe_query}&limit={max_results}&namespace=0&format=json"
        ),
        headers={"User-Agent": USER_AGENT},
    )
    with urlopen(request, timeout=15) as response:
        payload = json.loads(response.read().decode("utf-8", errors="ignore"))

    titles = payload[1] if len(payload) > 1 else []
    snippets = payload[2] if len(payload) > 2 else []
    urls = payload[3] if len(payload) > 3 else []
    results: list[WebSearchResult] = []
    for title, snippet, url in zip(titles, snippets, urls):
        if not url:
            continue
        results.append(WebSearchResult(title=str(title), url=str(url), snippet=str(snippet) or str(title)))
    return results


def search_web(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """
    Run a lightweight web search using DuckDuckGo HTML results.

    Returns a normalized list of {title, url, snippet}.
    """
    strategies = (
        _search_web_html,
        _search_web_instant_answer,
        _search_web_wikipedia,
    )
    results: list[WebSearchResult] = []
    for strategy in strategies:
        try:
            results = strategy(query=query, max_results=max_results)
        except Exception:
            results = []
        if results:
            break

    if not results:
        # Keep a deterministic fallback payload for downstream steps.
        return [
            {
                "title": "Search unavailable",
                "url": "https://duckduckgo.com",
                "snippet": f"No usable search results for query: {query}",
            }
        ]
    return [result.to_dict() for result in results]


def fetch_page_text(url: str, max_chars: int = 6000) -> str:
    """
    Fetch a page and extract rough text content.
    """
    try:
        request = Request(url=url, headers={"User-Agent": USER_AGENT})
        with urlopen(request, timeout=15) as response:
            content_type = response.headers.get("Content-Type", "")
            body = response.read().decode("utf-8", errors="ignore")
    except Exception:
        return f"Unable to fetch page text for: {url}"
    if "json" in content_type.lower():
        try:
            parsed = json.loads(body)
            return json.dumps(parsed, ensure_ascii=True)[:max_chars]
        except json.JSONDecodeError:
            return body[:max_chars]
    return _strip_html(body)[:max_chars]
