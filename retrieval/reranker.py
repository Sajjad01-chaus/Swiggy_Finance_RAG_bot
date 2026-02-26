from sentence_transformers import CrossEncoder
from configs.settings import RERANKER_MODEL

class Reranker:
    def __init__(self):
        # 🔥 Upgraded to BGE Reranker Large
        self.model = CrossEncoder(RERANKER_MODEL)

    def rerank(self, query, retrieved_chunks, top_k=6):
        pairs = [(query, chunk["content"]) for chunk in retrieved_chunks]
        scores = self.model.predict(pairs)

        ranked_results = list(zip(retrieved_chunks, scores))
        ranked_results.sort(key=lambda x: x[1], reverse=True)

        return [chunk for chunk, _ in ranked_results[:top_k]]