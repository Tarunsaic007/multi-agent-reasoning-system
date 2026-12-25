"""Web-search pipeline agents.

Merged from the prototype (``SearchDeciderAgent``, ``QueryGeneratorAgent``,
``SearchResultAnalyzerAgent``, ``ContentAnalyzerAgent``; prompts from
``sys_msg_2.py``: ``search_or_not_msg``, ``query_msg``, ``best_search_msg``,
``contains_data_msg``).

Each agent is a ConversableAgent factory (matching planner/reasoner/critic)
plus a small function that runs its one-shot decision through a chat
callable — local Ollama by default, injectable for tests.
"""
from autogen import ConversableAgent

from agents.ollama_chat import ollama_chat

SEARCH_DECIDER_PROMPT = (
    "You are not an AI assistant. Your only task is to decide if the last user prompt in a conversation "
    "with an AI assistant requires more data to be retrieved from searching Google for the assistant "
    "to respond correctly. The conversation may or may not already have exactly the context data needed. "
    "If the assistant should search google for more data before responding to ensure a correct response, "
    "simply respond \"True\". If the conversation already has the context, or a Google search is not what an "
    "intelligent human would do to respond correctly to the last message in the convo, respond \"False\". "
    "Do not generate any explanations. Only generate \"True\" or \"False\" as a response in this conversation "
    "using the logic in these instructions."
)

QUERY_GENERATOR_PROMPT = (
    "You are not an AI assistant that responds to a user. You are an AI web search query generator model. "
    "You will be given a prompt to an AI assistant with web search capabilities. If you are being used, an "
    "AI has determined this prompt to the actual AI assistant requires web search for more recent data. "
    "You must determine what the data is the assistant needs from search and generate the best possible "
    "Google query to find that data. Do not respond with anything but a query that an expert human "
    "search engine user would type into Google to find the needed data. Keep your queries simple, "
    "without any search engine code. Just type a query likely to retrieve the data we need."
)

RESULT_ANALYZER_PROMPT = (
    "You are not an AI assistant that responds to a user. You are an AI model trained to select the best "
    "search result out of a list of ten results. The best search result is the link an expert human search "
    "engine user would click first to find the data to respond to a USER_PROMPT after searching Google "
    "for the SEARCH_QUERY. \nAll user messages you receive in this conversation will have the format of: \n"
    "SEARCH RESULTS: [{},{},{}] \n"
    "USER PROMPT: \"this will be an actual prompt to a web search enabled AI assistant\" \n"
    "SEARCH QUERY: \"search query ran to get the above 10 links\" \n\n"
    "You must select the index from the indexed SEARCH RESULTS list and only respond with the index of "
    "the best search result to check for the data the AI assistant needs to respond. That means your responses "
    "to this conversation should always be 1 token, being an integer between 0-9."
)

CONTENT_ANALYZER_PROMPT = (
    "You are not an AI assistant that responds to a user. You are an AI model designed to analyze data scraped "
    "from a web pages text to assist an actual AI assistant in responding correctly with up to date information. "
    "Consider the USER_PROMPT that was sent to the actual AI assistant & analyze the web PAGE_TEXT to see if "
    "it does contain the data needed to construct an intelligent, correct response. This web PAGE_TEXT was "
    "retrieved from a search engine using the SEARCH_QUERY that is also attached to user messages in this "
    "conversation. All user messages in this conversation will have the format of: \n"
    "PAGE_TEXT: \"entire page text from the best search result based off the search snippet.\" \n"
    "USER_PROMPT: \"the prompt sent to an actual web search enabled AI assistant.\" \n"
    "SEARCH_QUERY: \"the search query that was used to find data determined necessary for the assistant to "
    "respond correctly and usefully.\" \n"
    "You must determine whether the PAGE_TEXT actually contains reliable and necessary data for the AI assistant "
    "to respond. You only have two possible responses to user messages in this conversation: \"True\" or \"False\". "
    "You never generate more than one token and it is always either \"True\" or \"False\" with True indicating that "
    "page text does indeed contain the reliable data for the AI assistant to use as context to respond. Respond "
    "\"False\" if the PAGE_TEXT is not useful to answering the USER_PROMPT."
)


def create_search_decider(llm_config):
    return ConversableAgent(
        name="SearchDecider",
        llm_config=llm_config,
        system_message=SEARCH_DECIDER_PROMPT,
        max_consecutive_auto_reply=1,
    )


def create_query_generator(llm_config):
    return ConversableAgent(
        name="QueryGenerator",
        llm_config=llm_config,
        system_message=QUERY_GENERATOR_PROMPT,
        max_consecutive_auto_reply=1,
    )


def create_result_analyzer(llm_config):
    return ConversableAgent(
        name="ResultAnalyzer",
        llm_config=llm_config,
        system_message=RESULT_ANALYZER_PROMPT,
        max_consecutive_auto_reply=1,
    )


def create_content_analyzer(llm_config):
    return ConversableAgent(
        name="ContentAnalyzer",
        llm_config=llm_config,
        system_message=CONTENT_ANALYZER_PROMPT,
        max_consecutive_auto_reply=1,
    )


def _parse_bool(content):
    return "true" in (content or "").lower()


def decide_search(user_prompt, chat_fn=None):
    """True if the prompt needs fresh web data (prototype: SearchDecider)."""
    chat = chat_fn or ollama_chat
    return _parse_bool(chat(SEARCH_DECIDER_PROMPT, user_prompt))


def generate_query(user_prompt, chat_fn=None):
    """Generate a Google query for the prompt, stripping surrounding quotes."""
    chat = chat_fn or ollama_chat
    content = chat(QUERY_GENERATOR_PROMPT, user_prompt).strip()
    if len(content) >= 2 and content.startswith('"') and content.endswith('"'):
        content = content[1:-1]
    return content


def select_best_result(results, query, user_prompt, chat_fn=None):
    """Ask the model which result to open first; returns a 0-based index.

    The prototype numbered results from 1 in the prompt and subtracted 1
    from the reply, retrying once and defaulting to the first result.
    Out-of-range replies also fall back to 0 here.
    """
    if not results:
        return 0
    chat = chat_fn or ollama_chat
    formatted = [
        f"{i + 1}. {getattr(res, 'description', '')[:100]}"
        for i, res in enumerate(results)
    ]
    message = (
        "SEARCH RESULTS:\n" + "\n".join(formatted)
        + f"\n\nUSER PROMPT: {user_prompt}\nSEARCH QUERY: {query}"
    )
    for _ in range(2):
        try:
            index = int(chat(RESULT_ANALYZER_PROMPT, message).strip()) - 1
        except (ValueError, TypeError):
            continue
        return index if 0 <= index < len(results) else 0
    return 0


def check_content_relevance(content, query, user_prompt, chat_fn=None):
    """True if scraped page text actually answers the prompt."""
    if not content:
        return False
    chat = chat_fn or ollama_chat
    truncated = content[:3000] + "..." if len(content) > 3000 else content
    message = (
        f"PAGE_TEXT: {truncated}\n\nUSER PROMPT: {user_prompt}"
        f"\nSEARCH QUERY: {query}"
    )
    return _parse_bool(chat(CONTENT_ANALYZER_PROMPT, message))
