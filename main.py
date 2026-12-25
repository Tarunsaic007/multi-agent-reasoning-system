"""Command-line entry point.

Classifier labels the task, optional web search and uploaded-document
retrieval gather context, then Planner -> Reasoner -> Critic run in an
AutoGen group chat (see ``agents/group_chat.py``). The chat ends as
soon as the Critic approves the answer. For the web UI, run
``streamlit run app.py`` instead.
"""
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

import json, os
from datetime import datetime
from agents.classifier import classify_task
from agents.file_handler import handle_uploaded_file
from agents.group_chat import (
    convert_chat_messages,
    create_group_chat,
    extract_summary,
)
from agents.rag_utils import retrieve_relevant_chunks
from agents.rag_utils import is_context_relevant
from agents.web_search import perform_web_search, web_search_available

__all__ = ["convert_chat_messages", "extract_summary", "main"]


# Store last uploaded context (text + image descriptions)
uploaded_context = {}


def classify(user_input):
    """Classifier step before planning. Returns 'factual'/'procedural',
    or None (with a message) when Ollama is unavailable — the group chat
    still runs either way."""
    try:
        task_type = classify_task(user_input)
    except Exception as e:
        print(f"⚠️ Classifier unavailable ({e}); continuing without it.")
        return None
    print(f"🔎 Task classified as: {task_type}")
    return task_type


def web_context(user_input):
    """Optional web-search context. Only fetched when the SearchDecider
    agent says fresh data is needed and the optional dependencies are
    installed; returns '' and explains when skipped."""
    if not web_search_available():
        print("🌐 Web search skipped (optional dependencies not installed; "
              "see requirements-optional.txt).")
        return ""
    try:
        result = perform_web_search(user_input)
    except Exception as e:
        print(f"⚠️ Web search unavailable ({e}); continuing without it.")
        return ""
    return result[:3000] if result else ""


def run_task(user_input, context_block=""):
    """Run one Planner/Reasoner/Critic group chat; return its messages."""
    user_proxy, manager = create_group_chat(context_block)
    user_proxy.initiate_chat(manager, message=user_input)
    return manager.groupchat.messages


def main():
    try:
        # Create a unique memory filename for each session
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        memory_file = f"memory_{timestamp}.json"

        # Memory list for the current session
        conversation_memory = []

        # main loop
        while True:
            user_input = input("\n What task do you want the reasoning bot to handle? (type 'exit' to quit)\n> ")
            if user_input.strip().lower() == "exit":
                print(" Exiting reasoning bot.")
                break

            if user_input.strip().lower() == "upload":
                file_path = input("Enter the full path of the file you want to upload:\n> ")
                if not os.path.isfile(file_path):
                    print(" File does not exist. Please try again.")
                    continue
                try:
                    uploaded_file_text = handle_uploaded_file(file_path)
                    uploaded_context["raw"] = uploaded_file_text  # Save raw context for later retrieval

                    print("File uploaded and read successfully.")
                    print("\nYou can now ask a question about the uploaded file or (type 'exit' to quit).")
                    user_input = input("> ")
                    if user_input.strip().lower() == "exit":
                        print(" Exiting reasoning bot.")
                        break

                    task_type = classify(user_input)
                    context_block = "\n\n" + uploaded_file_text
                    if task_type:
                        context_block += f"\n\nTask type (from Classifier): {task_type}"
                    messages = run_task(user_input, context_block)

                    conversation_memory.append({
                        "timestamp": datetime.now().isoformat(),
                        "user_input": user_input,
                        "task_type": task_type,
                        "summary": extract_summary(messages),
                        "chat": convert_chat_messages(messages)
                    })
                    print("\n Task complete. Summary:\n", extract_summary(messages))

                except Exception as e:
                    print("Error reading file:", e)
                    continue

            else:
                print(f"\n Reasoning Bot is solving:\n'{user_input}'\n")

                # Classifier first (factual vs procedural), then optional
                # web search; both degrade gracefully without Ollama/deps.
                task_type = classify(user_input)
                search_context = web_context(user_input)

                retrieved_context = ""
                if "raw" in uploaded_context:
                    print("🔍 Retrieving relevant info from uploaded document...")
                    top_chunks = retrieve_relevant_chunks(user_input, uploaded_context["raw"], top_k=3)
                    print("\n🔍 Top retrieved chunks:")
                    for i, chunk in enumerate(top_chunks):
                        print(f"\n--- Chunk #{i+1} ---\n{chunk[:400]}...\n")

                    # Check relevance of retrieved content
                    if is_context_relevant(user_input, top_chunks, threshold=0.6):
                        retrieved_context = "\n\n".join(top_chunks)
                        print("✅ Retrieved context is relevant.")
                    else:
                        retrieved_context = ""
                        print("⚠️ Retrieved context NOT relevant. Falling back to LLM alone.")

                # Inject context into each agent's system message
                context_block = f"\n\nContext from uploaded file:\n{retrieved_context}"
                if task_type:
                    context_block += f"\n\nTask type (from Classifier): {task_type}"
                if search_context:
                    context_block += f"\n\nContext from web search:\n{search_context}"

                messages = run_task(user_input, context_block)

                conversation_memory.append({
                    "timestamp": datetime.now().isoformat(),
                    "user_input": user_input,
                    "task_type": task_type,
                    "summary": extract_summary(messages),
                    "chat": convert_chat_messages(messages)
                })

                # Critic verdict, not AutoGen's result.summary (which
                # defaults to echoing the original task).
                print("\n Task complete. Summary:\n", extract_summary(messages))

        # Save full session conversation to file
        with open(memory_file, "w", encoding="utf-8") as f:
            json.dump(conversation_memory, f, indent=2, ensure_ascii=False)

        print(f"\n💾 Chat history saved to: {memory_file}")
    except (EOFError, KeyboardInterrupt):
        print("\n Exiting reasoning bot.")


if __name__ == "__main__":
    main()
