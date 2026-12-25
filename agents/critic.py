from autogen import ConversableAgent
   
def create_critic(llm_config):
    return ConversableAgent(
        name="Critic",
        llm_config=llm_config,
        system_message="You are a Critic. Evaluate the Reasoner's answer. If it is correct, say it's good. If not, suggest improvements or corrections.",
        max_consecutive_auto_reply=2,
    )

