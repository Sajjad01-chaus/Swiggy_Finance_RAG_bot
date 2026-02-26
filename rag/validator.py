import numpy as np
from sentence_transformers import SentenceTransformer

# Re-using the same dense model to check semantic overlap
validator_model = SentenceTransformer("BAAI/bge-large-en-v1.5")

def validate_grounding(answer, context_chunks, threshold=0.50):
    """
    Checks if the generated answer has a semantic similarity to the provided context.
    If the similarity is too low, it likely hallucinated.
    """
    # If the model explicitly stated it couldn't find the answer, validation passes.
    if "I could not find this information" in answer:
        return True

    answer_emb = validator_model.encode([answer], normalize_embeddings=True)
    
    context_texts = [c["content"] for c in context_chunks]
    context_embs = validator_model.encode(context_texts, normalize_embeddings=True)

    # Calculate cosine similarity between answer and all context chunks
    similarities = np.dot(context_embs, answer_emb[0])
    
    # If the highest similarity score is above our threshold, it is grounded.
    return max(similarities) >= threshold