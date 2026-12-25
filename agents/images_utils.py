try:
    import pymupdf as fitz  # PyMuPDF (modern import name)
except ImportError:  # older PyMuPDF versions
    import fitz
import os
import subprocess
import zipfile
import uuid
import shutil
from PIL import Image

def extract_images_from_pdf(pdf_path, output_folder="extracted_images"):
    """
    Extracts images from a PDF and saves them as PNG files.
    Returns a list of image file paths.
    """
    os.makedirs(output_folder, exist_ok=True)
    doc = fitz.open(pdf_path)
    image_paths = []
    for page_index in range(len(doc)):
        for img_index, img in enumerate(doc[page_index].get_images(full=True)):
            xref = img[0]
            pix = fitz.Pixmap(doc, xref)

            # Convert CMYK or other unsupported colorspaces to RGB
            if pix.n >= 5:  # CMYK or with alpha
                pix = fitz.Pixmap(fitz.csRGB, pix)
            
            image_path = os.path.join(output_folder, f"image_{page_index}_{img_index}.png")
            pix.save(image_path)
            image_paths.append(image_path)
            pix = None
    return image_paths

def extract_images_from_docx(docx_path, output_dir="extracted_images"):
    """
    Extract images from a .docx file (Word document).
    Returns list of image file paths.
    """
    if not zipfile.is_zipfile(docx_path):
        return []

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    image_paths = []
    with zipfile.ZipFile(docx_path, 'r') as docx_zip:
        for file_name in docx_zip.namelist():
            if file_name.startswith("word/media/") and file_name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tiff")):
                data = docx_zip.read(file_name)
                ext = os.path.splitext(file_name)[-1]
                img_filename = os.path.join(output_dir, f"{uuid.uuid4()}{ext}")
                with open(img_filename, "wb") as f:
                    f.write(data)
                image_paths.append(img_filename)

    return image_paths


def describe_image_with_llava(image_path):
    """
    Uses Ollama + LLaVA to describe an image (e.g., chart or graph).
    Returns the text response.
    """
    prompt = "Describe the chart or graph in this image."
    # Fix subprocess command to match correct ollama CLI usage (no '-i' flag)
    command = ["ollama", "run", "llava", image_path]
    try:
        result = subprocess.run(
            command,
            input=prompt.encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True
        )
        return result.stdout.decode().strip()
    except subprocess.CalledProcessError as e:
        return f"[ERROR] LLaVA failed: {e.stderr.decode().strip()}"


def save_uploaded_image(image_path, output_folder="extracted_images"):
    """
    Copies a standalone image file to the extracted_images folder with a unique name.
    Returns the saved image path.
    """
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"No file found at: {image_path}")

    os.makedirs(output_folder, exist_ok=True)

    ext = os.path.splitext(image_path)[-1].lower()
    if ext not in ['.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff']:
        raise ValueError(f"Unsupported image format: {ext}")

    # Create unique name to avoid collisions
    unique_name = f"{uuid.uuid4()}{ext}"
    new_path = os.path.join(output_folder, unique_name)

    # Copy the original image to the new location
    shutil.copy(image_path, new_path)

    return new_path

