# RAG From Scratch

This project implements a Retrieval-Augmented Generation (RAG) system from scratch without frameworks like LangChain.

## Key Features
- Manual text chunking with clear semantic boundaries
- Embedding-based retrieval using cosine similarity
- Explicit top-k and similarity threshold gating
- Programmatic refusal when relevant context is missing
- Local LLM inference using Hugging Face (FLAN-T5)
- Deterministic generation to reduce hallucinations

## Why This Project
Most RAG implementations rely on high-level frameworks that hide failure modes.
This project focuses on correctness, debuggability, and understanding retrieval behavior.

## Tech Stack
- Python
- Hugging Face Transformers
- Sentence-Transformers
- PyTorch

## How It Works
1. Documents are chunked into semantically coherent units
2. Each chunk is embedded into a vector space
3. Queries are embedded and matched using cosine similarity
4. Retrieval applies top-k and similarity threshold gating
5. The LLM is only called if sufficient evidence exists
