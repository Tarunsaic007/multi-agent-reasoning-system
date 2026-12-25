"""Tests for the live-run bug fixes and the Streamlit UI merge.

Covers: summary = Critic verdict (not the original task), Critic
approval terminates the group chat while rejection lets it continue,
group-chat wiring, and app.py import-safety / pipeline wiring with
stubbed dependencies (no Ollama, no Streamlit server).
"""
import sys
import types

import pytest

from agents.group_chat import (
    create_group_chat,
    critic_approves,
    extract_answer,
    extract_summary,
    is_termination_msg,
)

MESSAGES = [
    {"name": "UserProxy", "content": "What is 15% of 240?"},
    {"name": "Planner", "content": "1. Multiply 0.15 by 240."},
    {"name": "Reasoner", "content": "0.15 x 240 = 36"},
    {"name": "Critic", "content": "Correct. The result is indeed 36."},
]


# --- Bug 1: summary must be the Critic verdict, not the task ---

def test_extract_summary_returns_critic_verdict_not_task():
    assert extract_summary(MESSAGES) == "Correct. The result is indeed 36."


def test_extract_summary_falls_back_without_critic():
    assert extract_summary(MESSAGES[:3]) == "0.15 x 240 = 36"
    assert extract_summary([]) == ""


def test_extract_answer_returns_reasoner_answer():
    assert extract_answer(MESSAGES) == "0.15 x 240 = 36"


def test_main_reexports_extract_summary():
    import main

    assert main.extract_summary(MESSAGES) == "Correct. The result is indeed 36."


# --- Bug 2: Critic approval terminates; rejection continues ---

@pytest.mark.parametrize(
    "content",
    [
        "Correct. The result is indeed 36.",
        "It's good.",
        "APPROVED",
        "The answer is accurate and complete.",
    ],
)
def test_critic_approves_positive_verdicts(content):
    assert critic_approves(content) is True


@pytest.mark.parametrize(
    "content",
    [
        "Incorrect. 0.15 x 240 is 36, not 34.",
        "Good attempt, but it needs improvement.",
        "Not correct; suggest improvements to the calculation.",
        "The answer is wrong.",
        "",
        None,
    ],
)
def test_critic_approves_rejections_and_empty(content):
    assert critic_approves(content) is False


def test_termination_msg_only_on_critic_approval_or_terminate():
    assert is_termination_msg(
        {"name": "Critic", "content": "Correct, it's good."}
    ) is True
    # Rejection: chat continues so the Reasoner gets another turn.
    assert is_termination_msg(
        {"name": "Critic", "content": "Incorrect, please fix it."}
    ) is False
    # Approval words from other agents do not end the chat.
    assert is_termination_msg(
        {"name": "Reasoner", "content": "This is correct and good."}
    ) is False
    assert is_termination_msg(
        {"name": "Planner", "content": "TERMINATE"}
    ) is True
    assert is_termination_msg({"name": "Critic", "content": None}) is False
    assert is_termination_msg("not a dict") is False


def test_create_group_chat_wires_termination_and_context():
    user_proxy, manager = create_group_chat("\n\nContext from uploaded file:\nXYZ")
    assert user_proxy.name == "UserProxy"
    assert user_proxy.kwargs["is_termination_msg"] is is_termination_msg
    assert manager.kwargs["is_termination_msg"] is is_termination_msg
    agents = manager.groupchat.agents
    assert [a.name for a in agents] == ["Planner", "Reasoner", "Critic"]
    # Base prompts unchanged, context appended.
    assert agents[0].system_message.startswith("You are a Planner.")
    assert agents[0].system_message.endswith("XYZ")
    assert manager.groupchat.kwargs["max_round"] == 6
    assert manager.groupchat.kwargs["speaker_selection_method"] == "round_robin"


# --- Streamlit UI merge: import safety + pipeline wiring ---

def test_app_imports_without_streamlit_server_or_ollama():
    import app

    assert callable(app.main)
    assert callable(app.answer_question)
    assert callable(app.process_uploaded_file)
    # Nothing listening check must return a bool, never raise.
    assert isinstance(app.ollama_reachable(timeout=0.1), bool)


def test_app_process_uploaded_file_txt():
    import app

    text = app.process_uploaded_file("notes.txt", b"battery storage facts")
    assert "battery storage facts" in text


def test_app_answer_question_pipeline_with_stubs(monkeypatch):
    """answer_question wires Classifier -> search status -> group chat
    and returns Reasoner answer + Critic summary, all stubbed."""
    import agents.classifier as classifier_mod
    import agents.group_chat as group_chat_mod
    import agents.web_search as web_search_mod
    import app

    monkeypatch.setattr(classifier_mod, "classify_task", lambda q: "factual")
    monkeypatch.setattr(web_search_mod, "web_search_available", lambda: True)

    def fake_search(question, status_fn=None):
        status_fn("🔍 Generated search query: 15% of 240")
        status_fn("🌐 Scraping: https://example.com")
        status_fn("✅ Found relevant content")
        return "search context"

    monkeypatch.setattr(web_search_mod, "perform_web_search", fake_search)

    class FakeProxy:
        def initiate_chat(self, manager, message=None):
            manager.groupchat.messages = list(MESSAGES)

    def fake_create_group_chat(context_block=""):
        assert "Task type (from Classifier): factual" in context_block
        assert "Context from web search:\nsearch context" in context_block
        manager = types.SimpleNamespace(
            groupchat=types.SimpleNamespace(messages=[])
        )
        return FakeProxy(), manager

    monkeypatch.setattr(group_chat_mod, "create_group_chat", fake_create_group_chat)

    status_lines = []
    result = app.answer_question(
        "What is 15% of 240?", status_fn=status_lines.append
    )
    assert result["answer"] == "0.15 x 240 = 36"
    assert result["summary"] == "Correct. The result is indeed 36."
    assert result["task_type"] == "factual"
    assert "🔎 Task classified as: factual" in status_lines
    assert "🔍 Generated search query: 15% of 240" in status_lines
    assert "🌐 Scraping: https://example.com" in status_lines
    assert "✅ Found relevant content" in status_lines
    assert "🔍 Critic evaluating solution quality..." in status_lines
