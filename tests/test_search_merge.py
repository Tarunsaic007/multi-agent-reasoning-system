"""Tests for the merged Classifier + web-search pipeline.

No Ollama, network, or optional packages needed: chat calls are injected
fakes, and missing-dependency paths are simulated via sys.modules.
"""
import sys
import types

import pytest

from agents.classifier import (
    CLASSIFIER_PROMPT,
    classify_task,
    create_classifier,
    parse_classification,
)
from agents.config import llm_config
from agents.search_agents import (
    CONTENT_ANALYZER_PROMPT,
    QUERY_GENERATOR_PROMPT,
    RESULT_ANALYZER_PROMPT,
    SEARCH_DECIDER_PROMPT,
    check_content_relevance,
    create_content_analyzer,
    create_query_generator,
    create_result_analyzer,
    create_search_decider,
    decide_search,
    generate_query,
    select_best_result,
)
from agents.web_search import google_search, perform_web_search, scrape_webpage


def fake_chat(reply):
    calls = []

    def chat(system_message, user_message):
        calls.append((system_message, user_message))
        return reply

    chat.calls = calls
    return chat


# --- Classifier -------------------------------------------------------------
def test_classifier_factory_name_and_prompt():
    agent = create_classifier(llm_config)
    assert agent.name == "Classifier"
    assert agent.system_message == CLASSIFIER_PROMPT
    assert "'factual'" in agent.system_message
    assert "'procedural'" in agent.system_message
    assert agent.llm_config is llm_config


def test_parse_classification():
    assert parse_classification("procedural") == "procedural"
    assert parse_classification(" Procedural\n") == "procedural"
    assert parse_classification("factual") == "factual"
    assert parse_classification("unclear answer") == "factual"  # prototype default
    assert parse_classification("") == "factual"
    assert parse_classification(None) == "factual"


def test_classify_task_uses_classifier_prompt():
    chat = fake_chat("procedural")
    assert classify_task("How do I apply for a visa?", chat_fn=chat) == "procedural"
    assert chat.calls[0][0] == CLASSIFIER_PROMPT
    assert chat.calls[0][1] == "How do I apply for a visa?"


# --- Search agent factories / prompts ---------------------------------------
def test_search_agent_factories_names_and_prompts():
    agents = [
        (create_search_decider(llm_config), "SearchDecider", SEARCH_DECIDER_PROMPT),
        (create_query_generator(llm_config), "QueryGenerator", QUERY_GENERATOR_PROMPT),
        (create_result_analyzer(llm_config), "ResultAnalyzer", RESULT_ANALYZER_PROMPT),
        (create_content_analyzer(llm_config), "ContentAnalyzer", CONTENT_ANALYZER_PROMPT),
    ]
    for agent, name, prompt in agents:
        assert agent.name == name
        assert agent.system_message == prompt
    assert '"True"' in SEARCH_DECIDER_PROMPT and '"False"' in SEARCH_DECIDER_PROMPT
    assert "Google query" in QUERY_GENERATOR_PROMPT
    assert "SEARCH RESULTS" in RESULT_ANALYZER_PROMPT
    assert "PAGE_TEXT" in CONTENT_ANALYZER_PROMPT


def test_decide_search_parses_true_false():
    assert decide_search("latest news?", chat_fn=fake_chat("True")) is True
    assert decide_search("what is 2+2?", chat_fn=fake_chat("False")) is False


def test_generate_query_strips_surrounding_quotes():
    assert generate_query("q", chat_fn=fake_chat('"toronto weather today"')) == "toronto weather today"
    assert generate_query("q", chat_fn=fake_chat("toronto weather")) == "toronto weather"


class FakeResult:
    def __init__(self, url, description=""):
        self.url = url
        self.description = description


def test_select_best_result_converts_to_zero_based():
    results = [FakeResult("https://a.example", "first"),
               FakeResult("https://b.example", "second")]
    chat = fake_chat("2")
    assert select_best_result(results, "query", "prompt", chat_fn=chat) == 1
    assert "1. first" in chat.calls[0][1] and "2. second" in chat.calls[0][1]


def test_select_best_result_falls_back_on_garbage_and_out_of_range():
    results = [FakeResult("https://a.example")]
    assert select_best_result(results, "q", "p", chat_fn=fake_chat("banana")) == 0
    assert select_best_result(results, "q", "p", chat_fn=fake_chat("9")) == 0
    assert select_best_result([], "q", "p", chat_fn=fake_chat("1")) == 0


def test_check_content_relevance():
    assert check_content_relevance("", "q", "p", chat_fn=fake_chat("True")) is False
    assert check_content_relevance("page text", "q", "p", chat_fn=fake_chat("True")) is True
    assert check_content_relevance("page text", "q", "p", chat_fn=fake_chat("False")) is False


# --- web_search graceful degradation ----------------------------------------
@pytest.fixture
def missing_optional_deps(monkeypatch):
    # A None entry in sys.modules makes `import x` raise ImportError.
    monkeypatch.setitem(sys.modules, "googlesearch", None)
    monkeypatch.setitem(sys.modules, "trafilatura", None)


def test_google_search_missing_dep_returns_empty(missing_optional_deps, capsys):
    assert google_search("anything") == []
    assert "requirements-optional.txt" in capsys.readouterr().out


def test_scrape_webpage_missing_dep_returns_none(missing_optional_deps):
    assert scrape_webpage("https://example.com") is None


def test_perform_web_search_missing_deps_skips_without_chat(monkeypatch):
    monkeypatch.setattr("agents.web_search.web_search_available", lambda: False)
    chat = fake_chat("True")
    assert perform_web_search("latest news?", chat_fn=chat) is None
    assert chat.calls == []  # decider not even consulted without deps


def test_google_search_filters_invalid_urls(monkeypatch):
    stub = types.ModuleType("googlesearch")
    stub.search = lambda query, num_results=10, advanced=True: [
        FakeResult("https://ok.example", "good"),
        FakeResult("ftp://bad.example", "bad"),
    ]
    monkeypatch.setitem(sys.modules, "googlesearch", stub)
    results = google_search("query")
    assert [r.url for r in results] == ["https://ok.example"]


def test_scrape_webpage_adds_scheme_and_extracts(monkeypatch):
    stub = types.ModuleType("trafilatura")
    seen = {}
    stub.fetch_url = lambda url: seen.setdefault("url", url) or "<html>page</html>"
    stub.extract = lambda downloaded, **kw: "extracted text"
    monkeypatch.setitem(sys.modules, "trafilatura", stub)
    assert scrape_webpage("example.com/page") == "extracted text"
    assert seen["url"] == "https://example.com/page"


def test_perform_web_search_pipeline_with_stubs(monkeypatch):
    monkeypatch.setattr("agents.web_search.web_search_available", lambda: True)
    monkeypatch.setattr(
        "agents.web_search.google_search",
        lambda query: [FakeResult("https://a.example", "relevant page")],
    )
    monkeypatch.setattr(
        "agents.web_search.scrape_webpage", lambda url: "the answer is 42"
    )
    replies = iter(["True", "answer query", "1", "True"])  # decide, query, pick, check
    chat = lambda system, user: next(replies)
    assert perform_web_search("what is the answer?", chat_fn=chat) == "the answer is 42"


def test_perform_web_search_decider_says_no(monkeypatch):
    monkeypatch.setattr("agents.web_search.web_search_available", lambda: True)
    assert perform_web_search("what is 2+2?", chat_fn=fake_chat("False")) is None
