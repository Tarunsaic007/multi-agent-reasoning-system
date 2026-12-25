from autogen import ConversableAgent
        
def create_reasoner(llm_config):
    return ConversableAgent(
        name="Reasoner",
        llm_config=llm_config,
        system_message="You are a Reasoner. Follow the plan provided and solve the task. Do not evaluate quality or suggest changes.",
        max_consecutive_auto_reply=2,
    )


