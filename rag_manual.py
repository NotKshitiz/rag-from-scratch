from rag_step1 import text
from cosine import cosine_similarity
chunks = []
for paragraph in text.strip().split("\n\n"):
    chunk = paragraph.strip()
    if chunk:
        chunks.append(chunk)
    
print('CHUNKS:')
for i,c in enumerate(chunks):
    print(f"Chunk {i}:\n{c}")
    
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')
chunk_embeddings = []
for chunk in chunks:
    embedding = model.encode(chunk)
    chunk_embeddings.append(embedding)
query = "is there a mentioning of backpropagation in the text?"
query_embedding = model.encode(query)


scores = []

for idx, emd in enumerate(chunk_embeddings):
    score = cosine_similarity(query_embedding, emd)
    scores.append((idx, score))
print("\nSIMILARITY SCORES:")
for idx, score in scores:
    print(f"Chunk {idx}: {score:.3f}")

k = 2
threshold = .6
scores.sort(key=lambda x: x[1],reverse=True)

top_k = scores[:k]
final_chunks = [idx for idx,score in top_k if score >= threshold]

print("\nRETRIEVED CHUNKS:")
if not final_chunks:
    print("NOT FOUND IN MATERIAL")
else:
    for idx in final_chunks:
        print(f"\nChunk {idx}:\n{chunks[idx]}")

context = "\n\n".join(f"Chunk {idx}:\n{chunks[idx]}"
                      for idx in final_chunks)

prompt = f"""
You are a strict question-answering system.

RULES:
- Use ONLY the information in the CONTEXT below.
- Do NOT use any external knowledge.
- If the answer is not explicitly stated in the context, reply exactly:
  NOT FOUND IN MATERIAL

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
"""
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
import torch

def llm(prompt: str) -> str:
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=0.0,
            do_sample=False
        )

    return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()


if not final_chunks:
    print("NOT FOUND IN MATERIAL")
else:
    answer = llm(prompt)
    print(answer)
