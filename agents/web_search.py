"""Optional web-search utilities.

Merged from the prototype's ``google_search`` / ``scrape_webpage`` and its
``ResearchReasonerAgent.perform_web_search`` pipeline (decide -> query ->
search -> pick best result -> scrape -> relevance-check, up to 3 attempts).

The third-party packages (``googlesearch-python``, ``trafilatura``) are
optional: they are imported lazily, and every entry point degrades
gracefully (``[]`` / ``None`` with a clear message) when they are missing,
so the core app and tests run without them. Install with:
``pip install -r requirements-optional.txt``
"""
import importlib.util

from agents.search_agents import (
    check_content_relevance,
    decide_search,
    generate_query,
    select_best_result,
)

_INSTALL_HINT = (
    "Optional web-search dependencies are not installed; skipping web "
    "search. Install them with 'pip install -r requirements-optional.txt'."
)


def web_search_available():
    """True if both optional search packages are importable."""
    return (
        importlib.util.find_spec("googlesearch") is not None
        and importlib.util.find_spec("trafilatura") is not None
    )


def google_search(query, num_results=10):
    """Search Google, returning result objects with .url/.description.

    Returns [] when the optional dependency is missing or the search fails.
    """
    try:
        from googlesearch import search
    except ImportError:
        print(_INSTALL_HINT)
        return []
    try:
        results = list(search(query, num_results=num_results, advanced=True))
        return [res for res in results if res.url.startswith(("http://", "https://"))]
    except Exception as e:
        print(f"Search error: {e}")
        return []


def scrape_webpage(url):
    """Fetch a page and extract its main text; None on any failure."""
    try:
        import trafilatura
    except ImportError:
        print(_INSTALL_HINT)
        return None
    try:
        if not url.startswith(("http://", "https://")):
            url = "https://" + url.lstrip("/")
        downloaded = trafilatura.fetch_url(url)
        if downloaded is None:
            return None
        return trafilatura.extract(
            downloaded, include_formatting=True, include_links=True
        )
    except Exception as e:
        print(f"Scraping error: {e}")
        return None


def perform_web_search(user_prompt, chat_fn=None, status_fn=None):
    """Run the search pipeline; return relevant page text or None.

    Skips (returns None) when the SearchDecider says no search is needed,
    when optional dependencies are missing, or when no scraped result
    passes the ContentAnalyzer relevance check within 3 attempts.

    ``status_fn`` receives human-readable progress lines (search query,
    scraping, relevance result); it defaults to ``print`` for the CLI
    and the Streamlit UI passes its own status display.
    """
    status = status_fn or print
    if not web_search_available():
        status(_INSTALL_HINT)
        return None
    if not decide_search(user_prompt, chat_fn=chat_fn):
        return None

    query = generate_query(user_prompt, chat_fn=chat_fn)
    status(f"🔍 Generated search query: {query}")

    results = google_search(query)
    if not results:
        status("❌ No search results found")
        return None

    for _ in range(min(3, len(results))):
        best_idx = select_best_result(results, query, user_prompt, chat_fn=chat_fn)
        if not (0 <= best_idx < len(results)):
            continue
        url = results[best_idx].url
        status(f"🌐 Scraping: {url}")
        content = scrape_webpage(url)
        if content:
            if check_content_relevance(content, query, user_prompt, chat_fn=chat_fn):
                status("✅ Found relevant content")
                return content
            status("⚠️ Content not relevant, trying next result")
        else:
            status("⚠️ Failed to scrape content, trying next result")
        results.pop(best_idx)

    status("❌ No relevant content found in search results")
    return None
