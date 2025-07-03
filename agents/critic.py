from autogen import ConversableAgent

def create_critic(llm_config):
    return ConversableAgent(
        name="Critic",
        system_message="Evaluate reasoning quality. If satisfied, end with 'TERMINATE'.",
        llm_config=llm_config
    )
