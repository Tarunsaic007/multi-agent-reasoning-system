"""Shared helper for one-shot Ollama chat calls.

The prototype's classifier/search agents called ``ollama.chat`` directly.
Here the ``ollama`` package is imported lazily so the core app and the
test suite run without it; callers may also inject a ``chat_fn`` (used
by tests) with the signature ``chat_fn(system_message, user_message) -> str``.
"""
from agents.config import llm_config


def ollama_chat(system_message, user_message, model=None):
    """Send one system+user exchange to local Ollama and return the text.

    Raises ImportError with a clear message if the optional ``ollama``
    package is not installed; connection errors propagate to the caller,
    which decides how to degrade.
    """
    try:
        import ollama
    except ImportError as exc:
        raise ImportError(
            "The 'ollama' package is not installed. Install it with "
            "'pip install ollama' (see requirements-optional.txt) and make "
            "sure Ollama is running locally."
        ) from exc
    response = ollama.chat(
        model=model or llm_config["model"],
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ],
    )
    return response["message"]["content"]
