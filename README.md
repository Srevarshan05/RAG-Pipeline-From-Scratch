# RAG Pipeline From Scratch

This repository contains a small retrieval-augmented generation (RAG) pipeline built around document loading, chunking, embeddings, vector storage, and retrieval. The project is intentionally simple and instructional, with the implementation split into reusable modules so the workflow is easy to follow.

## Overview

The pipeline demonstrates how a set of documents can be loaded, split into chunks, embedded, stored in a vector database, and later queried for relevant context. The implementation is written as a learning-oriented project and is organized so that each step can be examined independently.

## Features

- Document ingestion from text and PDF sources
- Text chunking for retrieval workflows
- Embedding generation with sentence-transformers
- Persistent vector storage with Chroma
- Simple query-based retrieval
- Optional LLM-based answer generation with Groq

## Architecture

The project follows a straightforward pipeline:

1. Load documents from the data directory.
2. Split them into smaller chunks.
3. Generate embeddings for each chunk.
4. Store the embeddings in a vector database.
5. Retrieve relevant chunks for a user query.
6. Build a response from the retrieved context.

The repository structure is organized around this flow so each stage is easy to inspect.

![Pipeline architecture](assets/Pipeline.png)

## Folder Structure

- [notebooks](notebooks) - educational notebooks for the pipeline stages
- [src/rag_pipeline](src/rag_pipeline) - reusable implementation modules
- [examples](examples) - example entry points
- [data](data) - documents and vector store output
- [assets](assets) - diagrams and supporting files
- [docs](docs) - additional documentation

## Installation

This project uses Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows use .venv\Scripts\activate
pip install -r requirements.txt
```

## Setup

The notebooks and scripts rely on the project root being available on the Python path. Running from the repository root is sufficient for the included examples.

If you want to use the Groq-based answer generation path, create a `.env` file with a `GROQ_API_KEY` value.

```bash
GROQ_API_KEY=your_key_here
```

## Running the Project

You can run the example script from the repository root:

```bash
python examples/basic_pipeline.py
```

You can also open the notebooks in [notebooks](notebooks) to follow the pipeline step by step.

## Pipeline Overview

The pipeline is implemented in a small set of modules:

- [src/rag_pipeline/loading.py](src/rag_pipeline/loading.py) for document loading
- [src/rag_pipeline/chunking.py](src/rag_pipeline/chunking.py) for chunking
- [src/rag_pipeline/embeddings.py](src/rag_pipeline/embeddings.py) for embedding generation
- [src/rag_pipeline/vector_store.py](src/rag_pipeline/vector_store.py) for persistence
- [src/rag_pipeline/retrieval.py](src/rag_pipeline/retrieval.py) for retrieval logic
- [src/rag_pipeline/prompting.py](src/rag_pipeline/prompting.py) for response generation

## Example Usage

The example script demonstrates a basic flow using the package modules directly. The notebooks show the same workflow in a more interactive format.

## Technologies Used

- Python
- LangChain
- Chroma
- sentence-transformers
- PyMuPDF / PyPDF
- NumPy
- Groq (optional for LLM-based answer generation)

## Future Improvements

Potential follow-up work includes:

- Adding a more complete CLI interface
- Supporting additional document formats
- Improving retrieval evaluation and testing
- Packaging the project as an installable module
