"""
pipeline.py — RAG pipeline: retrieves context and generates answers with citations.
"""
from typing import Dict, Any, List

from retriever import RAGRetriever
from llm import PerplexityLLM


class RAGPipeline:
    def __init__(self, retriever: RAGRetriever, llm: PerplexityLLM):
        self.retriever = retriever
        self.llm = llm
        self.history: List[Dict[str, Any]] = []

    def query(self, question: str, top_k: int = 5, min_score: float = 0.1) -> Dict[str, Any]:
        results = self.retriever.retrieve(question, top_k=top_k, score_threshold=min_score)

        if not results:
            return {"question": question, "answer": "No relevant context found.", "sources": []}

        context = "\n\n".join([doc["content"] for doc in results])
        sources = [
            {
                "source": doc["metadata"].get("source_file", "unknown"),
                "page": doc["metadata"].get("page", "unknown"),
                "score": round(doc["similarity_score"], 4),
                "preview": doc["content"][:120] + "...",
            }
            for doc in results
        ]

        prompt = f"""Use the following context to answer the question concisely.

Context:
{context}

Question: {question}

Answer:"""

        answer = self.llm.invoke([prompt])

        citations = "\n".join(
            [f"[{i+1}] {s['source']} (page {s['page']}, score {s['score']})" for i, s in enumerate(sources)]
        )
        answer_with_citations = f"{answer}\n\nSources:\n{citations}"

        entry = {"question": question, "answer": answer, "sources": sources}
        self.history.append(entry)

        return {"question": question, "answer": answer_with_citations, "sources": sources}
