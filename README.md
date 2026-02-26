# 🧠 Swiggy Annual Report AI Assistant  
## High-Precision, Audit-Grade RAG System for Financial Analysi
---

# 🚀 Quick Start Guide

Follow these steps to run the project locally.

## 1️⃣ Clone the Repository

```bash
git clone <your-repo-url>
cd Swiggy_RAG
2️⃣ Create Virtual Environment (Recommended)
python -m venv myvenv
source myvenv/bin/activate      # Mac/Linux
myvenv\Scripts\activate         # Windows
3️⃣ Install Dependencies
pip install -r requirements.txt
```
4️⃣ Add Annual Report PDF
Place the Swiggy FY 2024–25 Annual Report PDF inside:
```
data/swiggy_latest_annual_report.pdf
```
5️⃣ Build Vector Index (One-Time Step)

This will:

Extract text and tables

Chunk documents

Generate embeddings

Build FAISS index

Save retriever.pkl

python build_index.py

⚠️ This step may take several minutes depending on hardware.

6️⃣ Launch the Application
streamlit run app.py

Open the browser at:

http://localhost:8501

You can now start asking financial questions.

## 🏗 System Architecture

The pipeline follows a multi-stage structured retrieval process:


PDF → Structured Extraction → Smart Chunking → Dense Embeddings
→ Hybrid Retrieval (FAISS + BM25)
→ Cross-Encoder Reranking
→ LLM Answer Generation
→ Semantic Grounding Validation


---

### 📄 1️⃣ Document Ingestion

We use `pdfplumber` to:

- Extract narrative text per page  
- Extract tables separately  
- Preserve page metadata  
- Preserve financial table structure  

Each page produces:

```json
{
  "text": "...",
  "tables": [...],
  "metadata": {
      "page": X,
      "source": "Swiggy_Annual_Report"
  }
}
```
Tables are kept intact and stored as isolated chunks to prevent financial number fragmentation.

### ✂ 2️⃣ Smart Chunking Strategy

We use RecursiveCharacterTextSplitter with tuned parameters:

chunk_size = 900

chunk_overlap = 250

Why?

Smaller chunks fragment KPI blocks

Larger chunks preserve executive summary integrity

Overlap ensures financial definitions remain connected

Tables are never split.

### 🔎 3️⃣ Hybrid Retrieval (Dense + Sparse)

We combine:

Dense Retrieval

Model: BAAI/bge-large-en-v1.5

Indexed using FAISS (Inner Product with normalized embeddings)

Sparse Retrieval

BM25 for exact keyword recall (e.g., EBITDA, GOV, MTU)

Adaptive Weighting

Query intent detection modifies retrieval weights:

Query Type	Dense	BM25
Financial	0.55	0.45
Annexure	0.50	0.50
General	0.60	0.40
🎯 Financial-Specific Boosting

To improve precision for structured financial questions:

Financial tables receive a relevance boost

Executive KPI sections receive metadata-aware boosting

Glossary sections are not over-weighted

This prevents definition chunks from outranking KPI blocks.

### 🧠 4️⃣ Cross-Encoder Reranking

Model: BAAI/bge-reranker-large

Why?

Bi-encoders are good for recall

Cross-encoders are superior for precision

Financial documents require semantic nuance

Top-K retrieved chunks are reranked for highest contextual alignment.

### 🤖 5️⃣ Controlled LLM Generation

Model: llama-3.3-70b-versatile (Groq API)

Temperature: 0.0

Max Tokens: 800

The strict SYSTEM_PROMPT enforces:

No hallucination

Page-level citations

No external knowledge

No unstated calculations

No over-answering

The model behaves like a financial auditor.

### 🛡 6️⃣ Anti-Hallucination Guard

We implemented semantic grounding validation:

Embed generated answer

Compare against retrieved context

If similarity < threshold → reject answer

Threshold:

GROUNDING_THRESHOLD = 0.60–0.65

If validation fails:

"I could not find this information in the Swiggy Annual Report."

This guarantees safety.

## ⚡ Performance Optimization

To prevent long startup times:

Embeddings are precomputed

FAISS index is stored

Retriever loads prebuilt index

No re-embedding at runtime

GPU is auto-detected if available

Falls back to CPU gracefully


## 🎯 What Makes This Advanced?

This is not a basic RAG demo.

It includes:

Hybrid retrieval with adaptive weighting

Cross-encoder precision reranking

Metadata-aware boosting

Structured financial chunk handling

Strict audit-mode prompt design

Semantic grounding validator

Performance-optimized vector store

Conservative answer enforcement

## 🏁 Conclusion

This system demonstrates how to build a reliable, financial-grade AI assistant capable of analyzing structured annual reports with high factual precision and minimal hallucination risk.

It balances:

Retrieval engineering

Prompt design

LLM control

Safety enforcement

Performance optimization
