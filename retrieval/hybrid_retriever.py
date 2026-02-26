import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

from configs.settings import (
    EMBEDDING_MODEL,
    RETRIEVAL_TOP_K,
    DENSE_WEIGHT,
    BM25_WEIGHT
)


class HybridRetriever:
    """
    Hybrid Retriever with:
    - Precomputed embeddings
    - FAISS dense retrieval
    - BM25 sparse retrieval
    - Adaptive weighting
    - Financial boosting
    """

    def __init__(self, vector_store_path="retriever.pkl"):

        # ======================================================
        # Load precomputed vector store
        # ======================================================
        with open(vector_store_path, "rb") as f:
            data = pickle.load(f)

        self.chunks = data["chunks"]
        self.embeddings = data["embeddings"]
        self.index = data["faiss_index"]

        # Only load embedding model for query encoding
        self.model = SentenceTransformer(EMBEDDING_MODEL)

        # ======================================================
        # Build BM25 Index (lightweight)
        # ======================================================
        tokenized_corpus = [
            chunk["content"].lower().split()
            for chunk in self.chunks
        ]
        self.bm25 = BM25Okapi(tokenized_corpus)

    # ==========================================================
    # Query Intent Detection
    # ==========================================================
    def _detect_query_type(self, query: str) -> str:
        q = query.lower()

        if any(term in q for term in [
            "revenue", "loss", "profit", "ebitda", "gov",
            "net", "mtu", "capital", "equity", "financial"
        ]):
            return "financial"

        if any(term in q for term in [
            "subsidiary", "annexure", "standalone"
        ]):
            return "annexure"

        if any(term in q for term in [
            "risk", "esg", "sustainability", "governance"
        ]):
            return "disclosure"

        return "general"

    # ==========================================================
    # Retrieval
    # ==========================================================
    def retrieve(self, query: str, top_k: int = RETRIEVAL_TOP_K):

        query_type = self._detect_query_type(query)

        # ------------------------------------------------------
        # Adaptive weighting
        # ------------------------------------------------------
        if query_type == "financial":
            dense_w = 0.55
            bm25_w = 0.45
        elif query_type == "annexure":
            dense_w = 0.50
            bm25_w = 0.50
        else:
            dense_w = DENSE_WEIGHT
            bm25_w = BM25_WEIGHT

        # ------------------------------------------------------
        # Dense retrieval (FAISS)
        # ------------------------------------------------------
        query_emb = self.model.encode(
            [query],
            normalize_embeddings=True
        )

        dense_scores, dense_ids = self.index.search(query_emb, top_k)

        # ------------------------------------------------------
        # Sparse retrieval (BM25)
        # ------------------------------------------------------
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)

        if max(bm25_scores) > 0:
            bm25_norm = bm25_scores / max(bm25_scores)
        else:
            bm25_norm = bm25_scores

        bm25_top_ids = np.argsort(bm25_norm)[::-1][:top_k]

        # ------------------------------------------------------
        # Merge candidates
        # ------------------------------------------------------
        candidates = set(dense_ids[0]).union(set(bm25_top_ids))
        scored_candidates = []

        for idx in candidates:

            dense_score = np.dot(query_emb[0], self.embeddings[idx])
            bm_score = bm25_norm[idx]

            final_score = (dense_w * dense_score) + (bm25_w * bm_score)

            chunk = self.chunks[idx]
            metadata = chunk["metadata"]

            # --------------------------------------------------
            # Financial table boost (balanced)
            # --------------------------------------------------
            if query_type == "financial" and chunk["content"].startswith("Financial Table:"):
                final_score += 0.08

            # --------------------------------------------------
            # Section-aware boost (balanced)
            # --------------------------------------------------
            if query_type == "financial" and metadata.get("section") == "financial_statement":
                final_score += 0.04

            scored_candidates.append((idx, final_score))

        scored_candidates.sort(key=lambda x: x[1], reverse=True)

        top_indices = [idx for idx, _ in scored_candidates[:top_k]]

        return [self.chunks[i] for i in top_indices]