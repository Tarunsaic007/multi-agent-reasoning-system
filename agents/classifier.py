"""Task Classifier agent.

Merged from the prototype (``TaskClassifierAgent`` in the original
Kinectrics codebase, prompt from ``sys_msg_2.task_classifier_msg``).
Classifies a user task as ``factual`` or ``procedural`` before planning,
so factual questions can lean on retrieval/search and procedural ones
on the Planner's step-by-step plan.
"""
from autogen import ConversableAgent

from agents.ollama_chat import ollama_chat

CLASSIFIER_PROMPT = (
    "Classify user questions into these categories:\n"
    "1. 'factual': Questions seeking specific information (who, what, when, where, how many)\n"
    "2. 'procedural': Requests for step-by-step instructions, plans, or methods\n\n"
    "Examples:\n"
    "- 'Who won the 2023 World Cup?' → factual\n"
    "- 'How do I apply for a visa?' → procedural\n"
    "- 'What's the capital of France?' → factual\n"
    "- 'Plan a workout routine for beginners' → procedural\n"
    "- 'Explain quantum computing' → factual\n"
    "- 'What are the steps to bake a cake?' → procedural\n\n"
    "Respond with just one word: 'factual' or 'procedural'"
)


def create_classifier(llm_config):
    return ConversableAgent(
        name="Classifier",
        llm_config=llm_config,
        system_message=CLASSIFIER_PROMPT,
        max_consecutive_auto_reply=1,
    )


def parse_classification(content):
    """Extract 'factual'/'procedural' from a model reply (default factual,
    as in the prototype)."""
    text = (content or "").lower().strip()
    if "procedural" in text:
        return "procedural"
    return "factual"


def classify_task(user_prompt, chat_fn=None):
    """Classify a task via the local model. ``chat_fn`` is injectable
    for tests; by default the lazy Ollama helper is used."""
    chat = chat_fn or ollama_chat
    return parse_classification(chat(CLASSIFIER_PROMPT, user_prompt))
