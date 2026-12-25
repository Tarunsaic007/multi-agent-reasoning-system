import os
from PyPDF2 import PdfReader
from docx import Document

def read_txt(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()

def read_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        # extract_text() returns None for pages with no extractable text
        # (e.g. scanned/image-only pages); treat those as empty.
        text += page.extract_text() or ""
    return text

def read_docx(file_path):
    doc = Document(file_path)
    return "\n".join([para.text for para in doc.paragraphs])

def extract_file_text(file_path):
    ext = os.path.splitext(file_path)[-1].lower()
    if ext == '.txt':
        return read_txt(file_path)
    elif ext == '.pdf':
        return read_pdf(file_path)
    elif ext == '.docx':
        return read_docx(file_path)
    else:
        raise ValueError("Unsupported file type. Only .txt, .pdf, and .docx are supported.")
    

def generate_task_prompt(file_path: str, file_content: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    truncated = file_content[:3000] + ("..." if len(file_content) > 3000 else "")
    
    if ext == ".pdf":
        return f"Here is a PDF document:\n\n{truncated}\n\nCan you summarize the main ideas and structure?"
    elif ext == ".docx":
        return f"Here is a DOCX document:\n\n{truncated}\n\nCan you summarize the content and highlight key points?"
    elif ext == ".xlsx":
        return f"Here is an Excel file (converted to text):\n\n{truncated}\n\nPlease extract any tables and analyze patterns or insights."
    elif ext == ".txt":
        return f"Here is a plain text file:\n\n{truncated}\n\nWhat are the key takeaways from this text?"
    else:
        return f"Here is a file:\n\n{truncated}\n\nPlease summarize and extract any useful information."

