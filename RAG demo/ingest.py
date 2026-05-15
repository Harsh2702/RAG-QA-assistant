"""
ingest.py — Load PDFs, split into chunks, embed with SentenceTransformer,
            and persist to ChromaDB.
"""
import uuid
from pathlib import Path
from typing import List

import numpy as np
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

from retriever import EmbeddingManager, VectorStore


def load_pdfs(pdf_directory: str) -> List[Document]:
    pdf_dir = Path(pdf_directory)
    pdf_files = list(pdf_dir.glob("**/*.pdf"))
    print(f"Found {len(pdf_files)} PDF files")

    all_documents = []
    for pdf_file in pdf_files:
        print(f"Loading: {pdf_file.name}")
        try:
            loader = PyPDFLoader(str(pdf_file))
            docs = loader.load()
            for doc in docs:
                doc.metadata["source_file"] = pdf_file.name
                doc.metadata["file_type"] = "pdf"
            all_documents.extend(docs)
        except Exception as e:
            print(f"  Skipped {pdf_file.name}: {e}")

    print(f"Total pages loaded: {len(all_documents)}")
    return all_documents


def split_documents(documents: List[Document], chunk_size=1000, chunk_overlap=200) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")
    return chunks


def ingest(pdf_directory: str = "data/", persist_directory: str = "data/"):
    documents = load_pdfs(pdf_directory)
    chunks = split_documents(documents)

    embedding_manager = EmbeddingManager()
    vector_store = VectorStore(persist_directory=persist_directory)

    texts = [doc.page_content for doc in chunks]
    embeddings = embedding_manager.generate_embeddings(texts)
    vector_store.add_documents(chunks, embeddings)

    print("Ingestion complete.")
    return embedding_manager, vector_store


if __name__ == "__main__":
    ingest()
