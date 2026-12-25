"""Stub heavy/external modules so tests run without Ollama, model
downloads, or autogen/PyMuPDF/Pillow installed."""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class FakeConversableAgent:
    def __init__(self, name=None, llm_config=None, system_message=None, **kwargs):
        self.name = name
        self.llm_config = llm_config
        self.system_message = system_message
        self.kwargs = kwargs

    def update_system_message(self, system_message):
        self.system_message = system_message


class FakeGroupChat:
    def __init__(self, agents=None, messages=None, **kwargs):
        self.agents = agents or []
        self.messages = messages or []
        self.kwargs = kwargs


class FakeGroupChatManager:
    def __init__(self, groupchat=None, llm_config=None, **kwargs):
        self.groupchat = groupchat
        self.llm_config = llm_config
        self.kwargs = kwargs


def _stub(name, **attrs):
    if name not in sys.modules:
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        sys.modules[name] = mod
    return sys.modules[name]


_stub(
    "autogen",
    ConversableAgent=FakeConversableAgent,
    GroupChat=FakeGroupChat,
    GroupChatManager=FakeGroupChatManager,
)
# sentence-transformers: import must not download/load a model in tests.
_stub(
    "sentence_transformers",
    SentenceTransformer=object,
    util=types.SimpleNamespace(cos_sim=lambda a, b: None),
)
_stub("fitz")  # PyMuPDF legacy name, only used for PDF image extraction
_stub("pymupdf")  # PyMuPDF modern import name
_stub("streamlit")  # app.py must import without a running Streamlit server
_stub("PIL", Image=object)
