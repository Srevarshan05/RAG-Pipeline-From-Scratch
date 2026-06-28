from __future__ import annotations

from typing import Any

from langchain_groq import ChatGroq


def build_rag_prompt(context: str, query: str) -> str:
    return f"""
Use the following context to answer the question concisely.

Context:
{context}

Question: {query}

Answer:
"""


def answer_with_rag(query: str, retriever: Any, llm: ChatGroq, top_k: int = 3) -> str:
    results = retriever.retrieve(query, top_k=top_k)
    context = "\n\n".join([doc["content"] for doc in results]) if results else " "

    if not context.strip():
        return "No Relevant Context found"

    prompt = build_rag_prompt(context, query)
    response = llm.invoke([prompt])
    return response.content
