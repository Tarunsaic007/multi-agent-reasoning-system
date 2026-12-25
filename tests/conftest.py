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
    GroupChat=object,
    GroupChatManager=object,
)
# sentence-transformers: import must not download/load a model in tests.
_stub(
    "sentence_transformers",
    SentenceTransformer=object,
    util=types.SimpleNamespace(cos_sim=lambda a, b: None),
)
_stub("fitz")  # PyMuPDF, only used for PDF image extraction
_stub("PIL", Image=object)
