import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

import json, os
from datetime import datetime
from autogen import ConversableAgent, GroupChat, GroupChatManager
from agents.config import llm_config
from agents.planner import create_planner
from agents.reasoner import create_reasoner
from agents.critic import create_critic
from agents.file_handler import handle_uploaded_file
from agents.rag_utils import retrieve_relevant_chunks
from agents.rag_utils import is_context_relevant


# Store last uploaded context (text + image descriptions)
uploaded_context = {}

# Format chat messages with correct roles
def convert_chat_messages(messages):
    formatted = []
    for msg in messages:
        role = "assistant" if msg["name"] in ["Planner", "Reasoner", "Critic"] else "user"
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
                    result = user_proxy.initiate_chat(manager, message=user_input)
            
                    conversation_memory.append({
                        "timestamp": datetime.now().isoformat(),
                        "user_input": user_input,
                        "summary": extract_summary(manager.groupchat.messages),
                        "chat": convert_chat_messages(manager.groupchat.messages)
                    })
              
                except Exception as e:
                    print("Error reading file:", e)
                    continue

            else:
                print(f"\n Reasoning Bot is solving:\n'{user_input}'\n")
                group_chat.messages.clear()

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
                for agent in [planner, reasoner, critic]:
                    base_msg = agent.system_message.split("\n\n")[0]
                    agent.update_system_message(base_msg + f"\n\nContext from uploaded file:\n{retrieved_context}")

                result = user_proxy.initiate_chat(manager, message=user_input)

                conversation_memory.append({
                    "timestamp": datetime.now().isoformat(),
                    "user_input": user_input,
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
