import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from ingestion.pdf_loader import load_pdf_with_tables
from ingestion.chunker import chunk_documents
from configs.settings import EMBEDDING_MODEL

PDF_PATH = "data/swiggy_latest_annual_report.pdf"

print("1. Loading PDF...")
documents = load_pdf_with_tables(PDF_PATH)

print("2. Chunking...")
chunks = chunk_documents(documents)
print(f"Total chunks: {len(chunks)}")

print("3. Creating embeddings...")
model = SentenceTransformer(EMBEDDING_MODEL)

embeddings = model.encode(
    [c["content"] for c in chunks],
    normalize_embeddings=True,
    show_progress_bar=True,
    batch_size=64
)

print("4. Building FAISS index...")
dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(np.array(embeddings))

print("5. Saving index data...")

with open("retriever.pkl", "wb") as f:
    pickle.dump({
        "chunks": chunks,
        "embeddings": embeddings,
        "faiss_index": index
    }, f)

print("Done.")