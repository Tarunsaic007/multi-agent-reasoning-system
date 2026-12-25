from autogen import ConversableAgent

def create_planner(llm_config):
    return ConversableAgent(
        name="Planner",
        llm_config=llm_config,
        system_message="You are a Planner. Break down the user task into small steps. Do not solve the task. Just outline the steps clearly.",
        max_consecutive_auto_reply=2,
    )
