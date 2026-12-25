import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, util

# Split text into manageable chunks
def chunk_text(text, chunk_size=500):
    paragraphs = re.split(r'\n\s*\n', text)
    chunks = []
    current_chunk = ""

    for para in paragraphs:
        if len(current_chunk) + len(para) <= chunk_size:
            current_chunk += para + "\n"
        else:
            chunks.append(current_chunk.strip())
            current_chunk = para + "\n"

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks

# Retrieve relevant chunks using TF-IDF
def retrieve_relevant_chunks(query, context_text, top_k=3):
    chunks = chunk_text(context_text)

    if not chunks:
        return []

    corpus = chunks + [query]  # last item is the question
    vectorizer = TfidfVectorizer().fit(corpus)
    vectors = vectorizer.transform(corpus)

    query_vector = vectors[-1]
    chunk_vectors = vectors[:-1]

    similarities = cosine_similarity(query_vector, chunk_vectors).flatten()
    top_indices = similarities.argsort()[-top_k:][::-1]

    return [chunks[i] for i in top_indices]

embedder = SentenceTransformer("all-MiniLM-L6-v2")

def is_context_relevant(question, retrieved_chunks, threshold=0.6):
    """
    Checks if the retrieved context is relevant to the question using cosine similarity.
    Returns True if at least one chunk is above threshold.
    """
    question_embedding = embedder.encode(question, convert_to_tensor=True)
    chunk_embeddings = embedder.encode(retrieved_chunks, convert_to_tensor=True)

    similarities = util.cos_sim(question_embedding, chunk_embeddings)[0]
    max_similarity = similarities.max().item()
    
    print(f"🔎 Max similarity with retrieved chunks: {max_similarity:.3f}")

    return max_similarity >= threshold

