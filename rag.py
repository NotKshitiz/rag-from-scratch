import numpy as np
import faiss
import torch
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from groq import Groq

embed_model = SentenceTransformer('all-MiniLM-L6-v2')


def extract_text_from_pdf(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text


def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
        i += chunk_size - overlap
    return chunks


def build_faiss_index(chunks):
    embeddings = np.array(
        [embed_model.encode(chunk) for chunk in chunks],
        dtype="float32"
    )
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index, embeddings


def retrieve(query, chunks, index, k=3, threshold=0.2):
    query_embedding = np.array(
        [embed_model.encode(query)],
        dtype="float32"
    )
    faiss.normalize_L2(query_embedding)
    scores, indices = index.search(query_embedding, k)
    results = list(zip(indices[0], scores[0]))
    final_chunks = [
        (idx, score) for idx, score in results
        if score >= threshold
    ]
    return final_chunks


def ask_groq(prompt, api_key):
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0
    )
    return response.choices[0].message.content.strip()


def build_prompt(query, chunks, retrieved):
    context = "\n\n".join(
        f"Chunk {idx}:\n{chunks[idx]}" for idx, score in retrieved
    )
    return f"""You are a strict question-answering system.

RULES:
- Use ONLY the information in the CONTEXT below.
- Do NOT use any external knowledge.
- If the answer is not explicitly stated in the context, reply exactly: NOT FOUND IN MATERIAL

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:"""