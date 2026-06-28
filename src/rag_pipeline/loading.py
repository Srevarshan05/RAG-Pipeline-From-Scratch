from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader, TextLoader
from langchain_core.documents import Document


def create_sample_documents(base_dir: str | os.PathLike[str] | None = None) -> dict[str, str]:
    """Create simple sample text files used by the example notebooks."""
    base_path = Path(base_dir or Path(__file__).resolve().parents[2] / "data")
    target_dir = base_path / "text_files"
    target_dir.mkdir(parents=True, exist_ok=True)

    sample_texts = {
        target_dir / "pest_detection_edge_ai.txt": """Odoiporous longicollis Pest Detection System

This project involves a non-invasive dual-mode edge-AI device designed specifically for the detection of the Odoiporous longicollis species in agricultural settings. It was engineered entirely as a solo development effort.

Key Features:
- Lightweight model deployed on a local Raspberry Pi 4B
- Operates entirely locally without reliance on cloud infrastructure services
- Dual-mode edge-AI capabilities for real-time quality control
- Officially published under Patent Application No. 202541116228 A

This system is built to provide rapid, on-device analysis for sustainable agricultural management.""",
        target_dir / "audio_liveness_verification.txt": """Real-Time Audio Deepfake and Liveness Verification

A comprehensive system designed to detect synthesized audio and verify human liveness in real-time, built with a modern web stack and advanced neural network architecture.

Key Features:
- React frontend with custom MediaRecorder configurations
- Efficient FastAPI backend integration
- Powered by the ECAPA-TDNN model for robust voice analysis
- Comprehensive academic project documentation

This architecture ensures secure and accurate audio validation for identity verification pipelines.""",
        target_dir / "acas_dhristi_predictive.txt": """ACAS Dhristi Predictive Capacity System

Developed as a solo participant, ACAS Dhristi is a predictive capacity advisory system built for advanced analytics and forecasting.

Key Features:
- Leverages XGBoost for high-performance gradient boosting
- Integrates Spatio-Temporal Graph Neural Networks (STGNNs)
- Designed to handle complex, time-series operational metrics

The framework provides deep analytical insights and actionable advisory data based on spatial and temporal patterns.""",
    }

    for path, content in sample_texts.items():
        path.write_text(content, encoding="utf-8")

    return {str(path): content for path, content in sample_texts.items()}


def load_documents_from_directory(directory: str | os.PathLike[str], file_type: str = "txt") -> list[Document]:
    """Load text or PDF documents from a directory."""
    directory_path = Path(directory)
    if not directory_path.exists():
        return []

    if file_type == "txt":
        loader = DirectoryLoader(
            str(directory_path),
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
            show_progress=False,
        )
        return loader.load()

    if file_type == "pdf":
        loader = DirectoryLoader(
            str(directory_path),
            glob="**/*.pdf",
            loader_cls=PyMuPDFLoader,
            show_progress=False,
        )
        return loader.load()

    raise ValueError(f"Unsupported file type: {file_type}")


def load_pdf_documents(pdf_directory: str | os.PathLike[str]) -> list[Document]:
    """Load PDF documents from a directory with basic metadata."""
    pdf_dir = Path(pdf_directory)
    if not pdf_dir.exists():
        return []

    all_documents: list[Document] = []

    for pdf_file in sorted(pdf_dir.glob("**/*.pdf")):
        try:
            loader = PyMuPDFLoader(str(pdf_file))
            documents = loader.load()

            for doc in documents:
                doc.metadata["source_file"] = pdf_file.name
                doc.metadata["file_type"] = "pdf"

            all_documents.extend(documents)
        except Exception as exc:
            print(f"Error processing {pdf_file.name}: {exc}")

    return all_documents
