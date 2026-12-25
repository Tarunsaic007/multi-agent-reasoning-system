"""Streamlit web UI — "Research Assistant".

Merged from the prototype UI (``main_1.py`` in the original codebase,
as seen in the project demo video) and rewired onto the clean agent
modules: Classifier (``agents/classifier.py``), the web-search pipeline
(``agents/search_agents.py`` + ``agents/web_search.py``), document
handling (``agents/file_handler.py``), TF-IDF retrieval
(``agents/rag_utils.py``) and the Planner/Reasoner/Critic group chat
(``agents/group_chat.py``). No agent logic is duplicated here.

Run with::

    pip install -r requirements.txt -r requirements-optional.txt
    streamlit run app.py

The CLI (``python main.py``) does not need Streamlit. This module is
import-safe: Streamlit and the agent modules are imported lazily, so
importing ``app`` never crashes when optional dependencies or Ollama
are missing — the UI reports setup problems instead.
"""
import json
import os
import tempfile
import urllib.request
from datetime import datetime

OLLAMA_HINT = (
    "Ollama does not look reachable. Start Ollama and pull the model "
    "(`ollama pull llama3`), then try again. Setup details are in the README."
)


def ollama_reachable(timeout=2):
    """True if a local Ollama server answers on localhost:11434."""
    try:
        with urllib.request.urlopen(
            "http://localhost:11434/api/tags", timeout=timeout
        ) as response:
            return response.status == 200
    except Exception:
        return False


def process_uploaded_file(filename, data):
    """Extract text (and image descriptions) from an uploaded file.

    Writes the bytes to a temp file and reuses the clean
    ``agents.file_handler.handle_uploaded_file`` (PDF/DOCX/TXT/image).
    Raises on unsupported/corrupt files; the UI turns that into an
    error message.
    """
    from agents.file_handler import handle_uploaded_file

    suffix = os.path.splitext(filename)[1].lower()
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        return handle_uploaded_file(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def answer_question(question, uploaded_raw="", status_fn=None):
    """Run the full pipeline for one question.

    Classifier -> optional web search -> uploaded-document retrieval ->
    Planner/Reasoner/Critic group chat (ends when the Critic approves).
    ``status_fn`` receives progress lines for display. Returns a dict
    with ``answer`` (Reasoner), ``summary`` (Critic verdict),
    ``task_type`` and the raw group-chat ``messages``.
    """
    status = status_fn or (lambda _line: None)

    from agents.classifier import classify_task
    from agents.group_chat import create_group_chat, extract_answer, extract_summary
    from agents.rag_utils import is_context_relevant, retrieve_relevant_chunks
    from agents.web_search import perform_web_search, web_search_available

    # 1. Classifier (factual vs procedural); degrade gracefully.
    task_type = None
    try:
        task_type = classify_task(question)
        status(f"🔎 Task classified as: {task_type}")
    except Exception as e:
        status(f"⚠️ Classifier unavailable ({e}); continuing without it.")

    # 2. Optional web search (SearchDecider decides; status lines for
    #    the generated query / scraping / relevance come from
    #    perform_web_search itself).
    search_context = ""
    if web_search_available():
        try:
            result = perform_web_search(question, status_fn=status)
            search_context = result[:3000] if result else ""
        except Exception as e:
            status(f"⚠️ Web search unavailable ({e}); continuing without it.")
    else:
        status(
            "🌐 Web search skipped (optional dependencies not installed; "
            "see requirements-optional.txt)."
        )

    # 3. Uploaded-document retrieval (TF-IDF top-3 + relevance check).
    retrieved_context = ""
    if uploaded_raw:
        status("🔍 Retrieving relevant info from uploaded document...")
        top_chunks = retrieve_relevant_chunks(question, uploaded_raw, top_k=3)
        if top_chunks:
            try:
                relevant = is_context_relevant(question, top_chunks, threshold=0.6)
            except Exception as e:
                # e.g. sentence-transformers/model unavailable: fall back
                # to the TF-IDF chunks the user uploaded the document for.
                status(f"⚠️ Relevance check unavailable ({e}); using top retrieved chunks.")
                relevant = True
            if relevant:
                retrieved_context = "\n\n".join(top_chunks)
                status("✅ Retrieved context is relevant.")
            else:
                status("⚠️ Retrieved context NOT relevant. Falling back to LLM alone.")

    # 4. Planner -> Reasoner -> Critic group chat.
    context_block = f"\n\nContext from uploaded file:\n{retrieved_context}"
    if task_type:
        context_block += f"\n\nTask type (from Classifier): {task_type}"
    if search_context:
        context_block += f"\n\nContext from web search:\n{search_context}"

    status("🤖 Planner → Reasoner → Critic working...")
    user_proxy, manager = create_group_chat(context_block)
    user_proxy.initiate_chat(manager, message=question)
    messages = manager.groupchat.messages

    status("🔍 Critic evaluating solution quality...")
    summary = extract_summary(messages)
    return {
        "answer": extract_answer(messages),
        "summary": summary,
        "task_type": task_type,
        "messages": messages,
    }


def main():
    import streamlit as st

    st.set_page_config(
        page_title="Research Assistant",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if "conversation" not in st.session_state:
        st.session_state.conversation = []
    if "uploaded_context" not in st.session_state:
        st.session_state.uploaded_context = ""
    if "uploaded_name" not in st.session_state:
        st.session_state.uploaded_name = None

    st.title("🔍 Research Assistant")
    st.markdown("Ask questions or upload documents for research and analysis")

    if not ollama_reachable():
        st.warning(OLLAMA_HINT)

    # Sidebar: document upload + memory controls (as in the original UI)
    with st.sidebar:
        st.header("📁 File Upload")
        uploaded_file = st.file_uploader(
            "Upload Document", type=["pdf", "docx", "txt"]
        )
        if st.button("Process Document"):
            if uploaded_file is None:
                st.warning("Choose a PDF, DOCX or TXT document first.")
            else:
                try:
                    with st.spinner(f"Processing {uploaded_file.name}..."):
                        text = process_uploaded_file(
                            uploaded_file.name, uploaded_file.getvalue()
                        )
                    st.session_state.uploaded_context = text
                    st.session_state.uploaded_name = uploaded_file.name
                    st.success(f"Uploaded: {uploaded_file.name}")
                except Exception as e:
                    st.error(f"Upload failed: {e}")

        if st.session_state.uploaded_name:
            st.header("📄 Uploaded Files")
            st.write(f"• {st.session_state.uploaded_name}")

        st.header("⚙️ Settings")
        if st.button("Clear Memory"):
            st.session_state.conversation = []
            st.session_state.uploaded_context = ""
            st.session_state.uploaded_name = None
            st.rerun()
        if st.button("Save Conversation"):
            if st.session_state.conversation:
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                memory_file = f"memory_{timestamp}.json"
                with open(memory_file, "w", encoding="utf-8") as f:
                    json.dump(
                        st.session_state.conversation, f, indent=2,
                        ensure_ascii=False,
                    )
                st.success(f"Conversation saved to: {memory_file}")
            else:
                st.warning("No conversation to save")

    # Chat history
    for message in st.session_state.conversation:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("summary"):
                st.caption(f"Critic: {message['summary']}")

    # Chat input
    user_input = st.chat_input("Type your question...")
    if user_input:
        st.session_state.conversation.append(
            {"role": "user", "content": user_input}
        )
        with st.chat_message("user"):
            st.markdown(user_input)

        status_lines = []

        def show_status(line):
            status_lines.append(line)
            st.info(line)

        try:
            with st.spinner("Thinking..."):
                result = answer_question(
                    user_input,
                    uploaded_raw=st.session_state.uploaded_context,
                    status_fn=show_status,
                )
        except Exception as e:
            st.error(f"Something went wrong: {e}\n\n{OLLAMA_HINT}")
            return

        with st.chat_message("assistant"):
            st.markdown(result["answer"])
            if result["summary"]:
                st.caption(f"Critic: {result['summary']}")
            with st.expander("Agent messages"):
                for msg in result["messages"]:
                    st.markdown(f"**{msg.get('name')}:** {msg.get('content')}")

        st.session_state.conversation.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "summary": result["summary"],
            }
        )


if __name__ == "__main__":
    main()
