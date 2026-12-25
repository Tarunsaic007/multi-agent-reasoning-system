import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

import json, os
from datetime import datetime
from autogen import ConversableAgent, GroupChat, GroupChatManager
from agents.config import llm_config
from agents.classifier import classify_task, create_classifier
from agents.planner import create_planner
from agents.reasoner import create_reasoner
from agents.critic import create_critic
from agents.file_handler import handle_uploaded_file
from agents.rag_utils import retrieve_relevant_chunks
from agents.rag_utils import is_context_relevant
from agents.web_search import perform_web_search, web_search_available


# Store last uploaded context (text + image descriptions)
uploaded_context = {}

# Format chat messages with correct roles
def convert_chat_messages(messages):
    formatted = []
    for msg in messages:
        role = "assistant" if msg["name"] in ["Classifier", "Planner", "Reasoner", "Critic"] else "user"
        formatted.append({
            "role": role,
            "name": msg["name"],
            "content": msg["content"]
        })
    return formatted

# Extract summary from Reasoner or Critic
def extract_summary(messages):
    for msg in reversed(messages):
        if msg["name"] in ["Critic"]:
            return msg["content"]
    return messages[-1]["content"] if messages else ""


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


def main():
    try:
        # Create a unique memory filename for each session
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        memory_file = f"memory_{timestamp}.json"

        # Memory list for the current session
        conversation_memory = []

        #file reading helper
        def read_file_content(file_path):
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
    
        #create agents
        user_proxy = ConversableAgent(
            name="UserProxy",
            llm_config=llm_config,
            is_termination_msg=lambda x: "TERMINATE" in x["content"],
            human_input_mode="NEVER"
        )

        classifier = create_classifier(llm_config)
        planner = create_planner(llm_config)
        reasoner = create_reasoner(llm_config)
        critic = create_critic(llm_config)

        # GroupChat setup
        group_chat = GroupChat(
            agents=[planner, reasoner, critic],
            messages=[],
            max_round=6,
            speaker_selection_method="round_robin",
        )

        manager = GroupChatManager(
            groupchat=group_chat,
            llm_config=llm_config,
        )


        #main loop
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
                    uploaded_context["raw"] = uploaded_file_text # Save raw context for later retrieval

                    for agent in [planner, reasoner, critic]:
                        agent.update_system_message(agent.system_message.split("\n\n")[0])  # Keep only the original base system message
                        new_system_msg = agent.system_message + "\n\n" + uploaded_file_text
                        agent.update_system_message(new_system_msg)       

                    print("File uploaded and read successfully.")
                    print("\nYou can now ask a question about the uploaded file or (type 'exit' to quit).")
                    user_input = input("> ")      
                    if user_input.strip().lower() == "exit":
                        print(" Exiting reasoning bot.")
                        break

                    group_chat.messages.clear()
                    task_type = classify(user_input)
                    result = user_proxy.initiate_chat(manager, message=user_input)

                    conversation_memory.append({
                        "timestamp": datetime.now().isoformat(),
                        "user_input": user_input,
                        "task_type": task_type,
                        "summary": extract_summary(manager.groupchat.messages),
                        "chat": convert_chat_messages(manager.groupchat.messages)
                    })
              
                except Exception as e:
                    print("Error reading file:", e)
                    continue

            else:
                print(f"\n Reasoning Bot is solving:\n'{user_input}'\n")
                group_chat.messages.clear()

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

                # Reset base system message and inject new context
                context_block = f"\n\nContext from uploaded file:\n{retrieved_context}"
                if task_type:
                    context_block += f"\n\nTask type (from Classifier): {task_type}"
                if search_context:
                    context_block += f"\n\nContext from web search:\n{search_context}"
                for agent in [planner, reasoner, critic]:
                    base_msg = agent.system_message.split("\n\n")[0]
                    agent.update_system_message(base_msg + context_block)

                result = user_proxy.initiate_chat(manager, message=user_input)

                conversation_memory.append({
                    "timestamp": datetime.now().isoformat(),
                    "user_input": user_input,
                    "task_type": task_type,
                    "summary": extract_summary(manager.groupchat.messages),
                    "chat": convert_chat_messages(manager.groupchat.messages)
                })
        
                print("\n Task complete. Summary:\n", result.summary)

        # Save full session conversation to file
        with open(memory_file, "w", encoding="utf-8") as f:
            json.dump(conversation_memory, f, indent=2, ensure_ascii=False)

        print(f"\n💾 Chat history saved to: {memory_file}")
    except (EOFError, KeyboardInterrupt):
        print("\n Exiting reasoning bot.")


if __name__ == "__main__":
    main()
