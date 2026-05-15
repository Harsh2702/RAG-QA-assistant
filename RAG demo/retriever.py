"""
retriever.py — Embedding generation, ChromaDB vector store, and RAG retrieval.
"""
import os
import uuid
from typing import List, Dict, Any

import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from langchain.schema import Document


class EmbeddingManager:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        print(f"Embedding dimension: {self.model.get_sentence_embedding_dimension()}")

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        return self.model.encode(texts, show_progress_bar=True)


class VectorStore:
    def __init__(self, collection_name: str = "pdf_documents", persist_directory: str = "data/"):
        os.makedirs(persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "PDF document embeddings for RAG"},
        )
        print(f"Vector store ready. Documents in collection: {self.collection.count()}")

    def add_documents(self, documents: List[Document], embeddings: np.ndarray):
        ids, metadatas, texts, emb_list = [], [], [], []
        for i, (doc, emb) in enumerate(zip(documents, embeddings)):
            ids.append(f"doc_{uuid.uuid4().hex[:8]}_{i}")
            meta = dict(doc.metadata)
            meta["doc_index"] = i
            meta["content_length"] = len(doc.page_content)
            metadatas.append(meta)
            texts.append(doc.page_content)
            emb_list.append(emb.tolist())

        self.collection.add(ids=ids, embeddings=emb_list, metadatas=metadatas, documents=texts)
        print(f"Added {len(documents)} documents. Total: {self.collection.count()}")


class RAGRetriever:
    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(self, query: str, top_k: int = 5, score_threshold: float = 0.0) -> List[Dict[str, Any]]:
        query_embedding = self.embedding_manager.generate_embeddings([query])[0]
        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
        )

        retrieved = []
        if results["documents"] and results["documents"][0]:
            for doc_id, document, metadata, distance in zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                similarity = 1 - distance
                if similarity >= score_threshold:
                    retrieved.append({
                        "id": doc_id,
                        "content": document,
                        "metadata": metadata,
                        "similarity_score": similarity,
                        "distance": distance,
                    })

        print(f"Retrieved {len(retrieved)} documents for: '{query}'")
        return retrieved
