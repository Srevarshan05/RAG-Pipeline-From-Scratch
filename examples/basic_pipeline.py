from pathlib import Path

from src.rag_pipeline import (
    EmbeddingManager,
    RAGRetriever,
    VectorStore,
    create_sample_documents,
    load_documents_from_directory,
    load_pdf_documents,
    split_documents,
)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    create_sample_documents(data_dir)
    text_documents = load_documents_from_directory(str(data_dir / "text_files"))
    pdf_documents = load_pdf_documents(str(data_dir / "pdf"))
    documents = text_documents + pdf_documents
    chunks = split_documents(documents)

    embedding_manager = EmbeddingManager()
    vectorstore = VectorStore(persist_directory=str(project_root / "data" / "vector_store"))
    embeddings = embedding_manager.generate_embeddings([doc.page_content for doc in chunks])
    vectorstore.add_documents(chunks, embeddings)

    retriever = RAGRetriever(vectorstore, embedding_manager)
    results = retriever.retrieve("What projects are described in the documents?", top_k=3)
    print(results)


if __name__ == "__main__":
    main()
