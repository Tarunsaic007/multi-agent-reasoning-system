import pytest

from agents.config import llm_config
from agents.critic import create_critic
from agents.file_handler import handle_uploaded_file
from agents.planner import create_planner
from agents.rag_utils import chunk_text, is_context_relevant, retrieve_relevant_chunks
from agents.reasoner import create_reasoner
from agents.utils import extract_file_text, generate_task_prompt, read_pdf, read_txt


# --- chunk_text -----------------------------------------------------------
def test_chunk_text_empty_and_blank():
    assert chunk_text("") == []
    assert chunk_text("   \n\n  ") == []
    assert chunk_text(None) == []


def test_chunk_text_splits_on_paragraphs_without_empty_chunks():
    text = "First paragraph about pumps.\n\n\n\nSecond paragraph about valves."
    chunks = chunk_text(text, chunk_size=40)
    assert len(chunks) == 2
    assert all(c.strip() for c in chunks)
    assert "pumps" in chunks[0] and "valves" in chunks[1]


def test_chunk_text_single_paragraph_larger_than_chunk_size():
    chunks = chunk_text("x" * 1000, chunk_size=500)
    assert len(chunks) == 1 and chunks[0]


# --- retrieve_relevant_chunks --------------------------------------------
CONTEXT = (
    "Centrifugal pumps move fluid using a rotating impeller and volute casing.\n\n"
    "Pressure relief valves protect vessels from overpressure events.\n\n"
    "Heat exchangers transfer thermal energy between two process streams."
)


def test_retrieve_ranks_relevant_chunk_first():
    results = retrieve_relevant_chunks("how do pumps move fluid", CONTEXT, top_k=2)
    assert results and "pumps" in results[0]


def test_retrieve_empty_context_or_query():
    assert retrieve_relevant_chunks("pumps", "") == []
    assert retrieve_relevant_chunks("", CONTEXT) == []


def test_retrieve_all_stopwords_does_not_crash():
    # TF-IDF vocabulary would be empty; must return [] instead of ValueError.
    assert retrieve_relevant_chunks("a I", "a I\n\nI a") == []


def test_is_context_relevant_empty_chunks_is_false_without_model():
    assert is_context_relevant("anything", []) is False


# --- utils ----------------------------------------------------------------
def test_read_txt_and_extract_dispatch(tmp_path):
    f = tmp_path / "note.txt"
    f.write_text("hello agents", encoding="utf-8")
    assert read_txt(str(f)) == "hello agents"
    assert extract_file_text(str(f)) == "hello agents"


def test_extract_unsupported_type_raises(tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("a,b", encoding="utf-8")
    with pytest.raises(ValueError):
        extract_file_text(str(f))


def test_read_pdf_handles_none_text_pages(monkeypatch):
    class FakePage:
        def __init__(self, text):
            self._text = text

        def extract_text(self):
            return self._text

    class FakeReader:
        def __init__(self, path):
            self.pages = [FakePage("Page one. "), FakePage(None), FakePage("Page three.")]

    monkeypatch.setattr("agents.utils.PdfReader", FakeReader)
    assert read_pdf("ignored.pdf") == "Page one. Page three."


def test_generate_task_prompt_by_extension():
    assert "PDF document" in generate_task_prompt("a.pdf", "content")
    assert "key takeaways" in generate_task_prompt("a.txt", "content")


# --- agent factories / config ---------------------------------------------
def test_agent_factories_names_and_prompts():
    planner = create_planner(llm_config)
    reasoner = create_reasoner(llm_config)
    critic = create_critic(llm_config)
    assert (planner.name, reasoner.name, critic.name) == ("Planner", "Reasoner", "Critic")
    assert "Break down" in planner.system_message
    assert "Follow the plan" in reasoner.system_message
    assert "Evaluate" in critic.system_message
    assert planner.llm_config is llm_config


def test_config_points_at_local_ollama():
    assert llm_config["model"] == "llama3"
    assert "localhost:11434" in llm_config["base_url"]


# --- file_handler -----------------------------------------------------------
def test_handle_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        handle_uploaded_file("/nonexistent/path/file.pdf")


def test_handle_txt_upload_returns_text(tmp_path):
    f = tmp_path / "doc.txt"
    f.write_text("uploaded content", encoding="utf-8")
    assert handle_uploaded_file(str(f)) == "uploaded content"


def test_handle_unsupported_upload_raises(tmp_path):
    f = tmp_path / "sheet.xlsx"
    f.write_text("nope", encoding="utf-8")
    with pytest.raises(ValueError):
        handle_uploaded_file(str(f))
