import os
from agents.utils import extract_file_text
from agents.images_utils import (extract_images_from_pdf,extract_images_from_docx,describe_image_with_llava,save_uploaded_image)

SUPPORTED_IMAGE_FORMATS = [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"]

def handle_uploaded_file(file_path):

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[-1].lower()
    combined_content = ""

    # Image-only file
    if ext in SUPPORTED_IMAGE_FORMATS:
        saved_img = save_uploaded_image(file_path) 
        description = describe_image_with_llava(file_path)
        combined_content += f"[Image from {file_path}]:\n{description}"
        return combined_content

    # Extract text (PDF, DOCX, TXT)
    text = extract_file_text(file_path)
    combined_content += text

    # Extract images and describe them
    image_paths = []
    if ext == ".pdf":
        image_paths = extract_images_from_pdf(file_path)
    elif ext == ".docx":
        image_paths = extract_images_from_docx(file_path)

    for path in image_paths:
        try:
            desc = describe_image_with_llava(path)
            combined_content += f"\n\n[Image from {path}]:\n{desc}"
        except Exception as e:
            combined_content += f"\n\n[Image from {path}]:\n[Error describing image: {e}]"

    return combined_content


    '''   
    # Extract and describe images
    image_paths = extract_images_from_pdf(file_path)
    image_descriptions = []

    if image_paths:
        print(f" Found {len(image_paths)} image(s). Describing them...")
        for image_path in image_paths:
            desc = describe_image_with_llava(image_path)
            image_descriptions.append((image_path, desc))
            print(f"\n Description for {image_path}:\n{desc}\n")
    else:
        print(" No images found in the document.")

    # Combine text + image info
    combined_info = uploaded_file_text
    for path, desc in image_descriptions:
        combined_info += f"\n\n[Image from {path}]:\n{desc}"
    '''   