# Architecture Notes

This project uses a compact RAG workflow:

1. Data is loaded from local text and PDF files.
2. Documents are split into chunks.
3. Embeddings are generated with sentence-transformers.
4. Chroma stores the embeddings persistently in the data directory.
5. A retriever looks up relevant chunks for a query.
6. An optional LLM call turns the retrieved context into a concise answer.
