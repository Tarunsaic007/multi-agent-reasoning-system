"""Shared Planner/Reasoner/Critic group-chat wiring.

Used by both entry points (``main.py`` CLI and ``app.py`` Streamlit UI)
so the two never drift apart. Agent names and prompts come from the
existing factories in ``agents/planner.py``, ``agents/reasoner.py`` and
``agents/critic.py`` and are unchanged.

Termination: the chat ends as soon as the Critic approves the answer
(or any agent says TERMINATE), instead of round-robining to
``max_round`` and wasting extra LLM calls. If the Critic rejects the
answer, the round-robin continues and the Reasoner gets another turn.
"""
import re

from autogen import ConversableAgent, GroupChat, GroupChatManager

from agents.config import llm_config
from agents.critic import create_critic
from agents.planner import create_planner
from agents.reasoner import create_reasoner

# Explicit rejection markers win over approval words, so e.g.
# "Good attempt, but it needs improvement" does NOT terminate the chat.
_REJECTION_MARKERS = (
    "incorrect",
    "not correct",
    "not good",
    "not approved",
    "is wrong",
    "are wrong",
    "needs improvement",
    "need improvement",
    "needs correction",
    "need correction",
    "suggest improvement",
    "suggest improvements",
    "should be corrected",
    "major error",
)

_APPROVAL_RE = re.compile(r"\b(correct|good|approved|accurate)\b")


def critic_approves(content):
    """True if a Critic message approves the Reasoner's answer.

    The Critic prompt says: "If it is correct, say it's good. If not,
    suggest improvements or corrections." So approval words count only
    when no explicit rejection marker is present.
    """
    text = (content or "").lower()
    if not text.strip():
        return False
    if any(marker in text for marker in _REJECTION_MARKERS):
        return False
    return bool(_APPROVAL_RE.search(text))


def is_termination_msg(message):
    """GroupChat termination predicate (pyautogen 0.2.x).

    ``GroupChatManager.run_chat`` checks this on every message appended
    to the group chat (messages carry the speaker's ``name``). The chat
    ends when the Critic approves, or when any agent says TERMINATE.
    """
    if not isinstance(message, dict):
        return False
    content = message.get("content") or ""
    if not isinstance(content, str):
        return False
    if "TERMINATE" in content:
        return True
    return message.get("name") == "Critic" and critic_approves(content)


def extract_summary(messages):
    """Summary of a finished chat: the Critic's verdict.

    Falls back to the last message when there is no Critic message.
    (AutoGen's ``result.summary`` defaults to the original task text,
    which is why this exists.)
    """
    for msg in reversed(messages or []):
        if msg.get("name") == "Critic" and msg.get("content"):
            return msg["content"]
    if messages:
        return messages[-1].get("content", "")
    return ""


def extract_answer(messages):
    """The Reasoner's latest answer (what the user actually asked for)."""
    for msg in reversed(messages or []):
        if msg.get("name") == "Reasoner" and msg.get("content"):
            return msg["content"]
    return extract_summary(messages)


def convert_chat_messages(messages):
    """Format group-chat messages with correct roles for memory JSON."""
    formatted = []
    for msg in messages or []:
        role = (
            "assistant"
            if msg.get("name") in ["Classifier", "Planner", "Reasoner", "Critic"]
            else "user"
        )
        formatted.append(
            {"role": role, "name": msg.get("name"), "content": msg.get("content")}
        )
    return formatted


def create_group_chat(context_block="", config=None):
    """Build fresh Planner/Reasoner/Critic agents + manager for one task.

    ``context_block`` (uploaded-document chunks, task type, web-search
    context) is appended to each agent's base system message, matching
    the original CLI behaviour. Fresh agents per task avoid stale
    context leaking between questions.

    Returns ``(user_proxy, manager)``; run with
    ``user_proxy.initiate_chat(manager, message=...)`` and read
    ``manager.groupchat.messages`` afterwards.
    """
    config = config or llm_config
    user_proxy = ConversableAgent(
        name="UserProxy",
        llm_config=config,
        is_termination_msg=is_termination_msg,
        human_input_mode="NEVER",
    )
    agents = [
        create_planner(config),
        create_reasoner(config),
        create_critic(config),
    ]
    if context_block:
        for agent in agents:
            agent.update_system_message(agent.system_message + context_block)
    group_chat = GroupChat(
        agents=agents,
        messages=[],
        max_round=6,
        speaker_selection_method="round_robin",
    )
    manager = GroupChatManager(
        groupchat=group_chat,
        llm_config=config,
        is_termination_msg=is_termination_msg,
    )
    return user_proxy, manager
