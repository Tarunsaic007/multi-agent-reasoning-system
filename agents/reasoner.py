from autogen import ConversableAgent

def create_reasoner(llm_config):
    return ConversableAgent(
        name="Reasoner",
        system_message="Solve tasks logically. Add 'TERMINATE' when done.",
        llm_config=llm_config
    )
