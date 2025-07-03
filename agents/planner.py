from autogen import ConversableAgent

def create_planner(llm_config):
    return ConversableAgent(
        name="Planner",
        system_message="Break the task into clear steps.",
        llm_config=llm_config
    )
