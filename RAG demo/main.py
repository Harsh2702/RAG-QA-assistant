"""
main.py — Entry point. Ingests PDFs into ChromaDB (first run only), then runs queries.

Usage:
    python main.py
    python main.py --ingest        # force re-ingest even if collection exists
    python main.py --query "your question here"
"""
import argparse
import os

from dotenv import load_dotenv

from ingest import load_pdfs, split_documents
from retriever import EmbeddingManager, VectorStore, RAGRetriever
from llm import PerplexityLLM
from pipeline import RAGPipeline

load_dotenv()

PDF_DIR = "data/"
PERSIST_DIR = "data/"


def build_pipeline(force_ingest: bool = False) -> RAGPipeline:
    embedding_manager = EmbeddingManager()
    vector_store = VectorStore(persist_directory=PERSIST_DIR)

    if force_ingest or vector_store.collection.count() == 0:
        print("Ingesting PDFs into vector store...")
        documents = load_pdfs(PDF_DIR)
        chunks = split_documents(documents)
        texts = [doc.page_content for doc in chunks]
        embeddings = embedding_manager.generate_embeddings(texts)
        vector_store.add_documents(chunks, embeddings)
    else:
        print(f"Using existing vector store ({vector_store.collection.count()} documents).")

    retriever = RAGRetriever(vector_store, embedding_manager)
    llm = PerplexityLLM()
    return RAGPipeline(retriever, llm)


def interactive_loop(pipeline: RAGPipeline):
    print("\nRAG QA Assistant ready. Type 'exit' to quit.\n")
    while True:
        question = input("Question: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue
        result = pipeline.query(question)
        print(f"\nAnswer:\n{result['answer']}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ingest", action="store_true", help="Force re-ingest PDFs")
    parser.add_argument("--query", type=str, help="Single question to ask")
    args = parser.parse_args()

    pipeline = build_pipeline(force_ingest=args.ingest)

    if args.query:
        result = pipeline.query(args.query)
        print(f"\nAnswer:\n{result['answer']}\n")
    else:
        interactive_loop(pipeline)


if __name__ == "__main__":
    main()
