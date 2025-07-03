from autogen import ConversableAgent, GroupChat, GroupChatManager
from agents.config import llm_config
from agents.planner import create_planner
from agents.reasoner import create_reasoner
from agents.critic import create_critic

user_proxy = ConversableAgent(
    name="UserProxy",
    llm_config=llm_config,
    is_termination_msg=lambda x: "TERMINATE" in x["content"],
    human_input_mode="NEVER"
)

while True:
    user_input = input("\n What task do you want the reasoning bot to handle? (type 'exit' to quit)\n> ")
    if user_input.strip().lower() == "exit":
        print(" Exiting reasoning bot.")
        break

    planner = create_planner(llm_config)
    reasoner = create_reasoner(llm_config)
    critic = create_critic(llm_config)

    group_chat = GroupChat(
        agents=[planner, reasoner, critic],
        messages=[],
        max_round=5,
        speaker_selection_method="auto"
    )

    manager = GroupChatManager(
        groupchat=group_chat,
        llm_config=llm_config
    )

    print(f"\n Reasoning Bot is solving:\n'{user_input}'\n")
    result = user_proxy.initiate_chat(manager, message=user_input)
    print("\n Task complete. Summary:\n", result.summary)
