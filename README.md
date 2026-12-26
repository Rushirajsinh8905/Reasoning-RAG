<div align="center">

<h1>🧠 Reasoning-RAG</h1>

<p><strong>Contextual · Adaptive · Strategic Reasoning over Retrieval-Augmented Generation</strong></p>

<p>
  <img src="https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Apple_Silicon-100%25_Local-silver?style=for-the-badge&logo=apple&logoColor=white"/>
  <img src="https://img.shields.io/badge/Gemma--2--2B--IT-MLX-FF6F00?style=for-the-badge&logo=google&logoColor=white"/>
  <img src="https://img.shields.io/badge/FAISS-Vector_Search-009688?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/LoRA-Fine--tuned-7B2FBE?style=for-the-badge"/>
</p>

<p><em>A production-grade RAG system that thinks before it retrieves — built entirely locally on Apple Silicon.</em></p>

</div>

---

## 🌟 The Problem With Standard RAG

Standard Retrieval-Augmented Generation (RAG) follows a brutally simple loop:

```
Query → Retrieve top-k chunks → Stuff into context → Generate
```

This works for trivial questions. It **breaks down** for anything real:
- 🟥 Retrieves loosely related chunks with no understanding of *why* they're needed
- 🟥 Treats every query identically — a simple factual lookup gets the same pipeline as a complex multi-domain question
- 🟥 No visibility into *how* the answer was constructed
- 🟥 Misses exact technical identifiers (function names, error codes, API flags) that dense search can't capture

**Reasoning-RAG solves all of this.**

---

## 💡 The Core Idea

> **Reasoning before retrieval, not after.**

Reasoning-RAG introduces a deliberate **thinking step** that happens *before the first vector lookup*. The system classifies the query, identifies what sub-questions must be answered, selects a retrieval strategy, and only then fetches evidence — in exactly the right way for that specific query.

```
Standard RAG:   Query ──────────────────────────────► Retrieve ► Generate
                                        
Reasoning-RAG:  Query ► Understand ► Classify ► Decompose ► Retrieve (Adaptive) ► Re-rank ► Reason ► Generate
```

Reasoning is applied at **two checkpoints** in the pipeline:

| Checkpoint | Purpose |
|---|---|
| **Pre-Retrieval** | Classify intent, decompose into sub-queries, select reasoning path |
| **Post-Retrieval** | Chain-of-thought synthesis across retrieved evidence before generation |

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         USER QUERY (natural language)                    │
└────────────────────────────────┬────────────────────────────────────────┘
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│              LAYER 1 · Contextual Query Understanding                    │
│   Intent · Entities · Scope · Ambiguity · Required reasoning type        │
└────────────────────────────────┬────────────────────────────────────────┘
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    LAYER 2 · Reasoning Engine                            │
│                                                                          │
│   ┌──────────────┐   ┌──────────────────┐   ┌────────────────────────┐  │
│   │ COMMONSENSE  │   │    ADAPTIVE      │   │      STRATEGIC         │  │
│   │ Single topic │   │ 2–3 sub-topics   │   │ Hierarchical, multi-   │  │
│   │ Direct fetch │   │ Parallel queries │   │ domain, tree retrieval │  │
│   └──────────────┘   └──────────────────┘   └────────────────────────┘  │
└────────────────────────────────┬────────────────────────────────────────┘
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│              LAYER 3 · Query Decomposer & Sub-query Planner              │
│         Produces ranked retrieval sub-tasks with expected answer types   │
└────────────────────────────────┬────────────────────────────────────────┘
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    LAYER 4 · Hybrid Retrieval                            │
│                                                                          │
│   ┌────────────────────────┐       ┌─────────────────────────────────┐   │
│   │   DENSE (FAISS)        │       │   SPARSE (BM25)                 │   │
│   │   bge-base-en-v1.5     │  ───► │   Exact keyword matching        │   │
│   │   Semantic similarity  │  RRF  │   Error codes, API names, flags │   │
│   └────────────────────────┘       └─────────────────────────────────┘   │
│                          Reciprocal Rank Fusion                           │
└────────────────────────────────┬────────────────────────────────────────┘
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│              LAYER 5 · Context-Aware Re-ranker                           │
│   ms-marco-MiniLM-L-6-v2 · Stack Exchange upvote & accepted-answer priors│
└────────────────────────────────┬────────────────────────────────────────┘
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│              LAYER 6 · Reasoning-Augmented Generator                     │
│   Gemma-2-2B-IT (MLX, LoRA fine-tuned) · Chain-of-thought prompting     │
│   Self-consistency decoding for strategic queries (3× generation)        │
└────────────────────────────────┬────────────────────────────────────────┘
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│              LAYER 7 · Structured Grounded Response                      │
│   Answer · Source attribution · Reasoning trace · Confidence signal      │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🔍 **Hybrid Retrieval** | FAISS dense search + BM25 sparse search fused via Reciprocal Rank Fusion (RRF). No compromise between semantic and keyword matching. |
| 🧩 **Three Reasoning Modes** | `commonsense` for simple factual queries, `adaptive` for multi-aspect questions, `strategic` for hierarchical, tree-structured retrieval. |
| 🎯 **Cross-Encoder Re-ranking** | `ms-marco-MiniLM-L-6-v2` re-scores candidates with Stack Exchange human preference signals (upvotes + accepted-answer status) baked in. |
| 🔗 **Chain-of-Thought Generation** | Every response is generated *after* explicit step-by-step reasoning across retrieved evidence — not a lookup, a synthesis. |
| 🔁 **Self-Consistency Decoding** | Strategic queries generate 3 candidate answers independently and return the highest-quality result. |
| 🛠️ **LoRA Fine-tuning** | Gemma-2-2B-IT fine-tuned on 49,781 Stack Overflow Q&A pairs via MLX LoRA. Best checkpoint at iter 1600 (−49.6% validation loss). |
| 📋 **Reasoning Traces** | Every response includes a full audit trail: sub-queries issued, chunks retrieved, how the answer was assembled. |
| 🍎 **100% Local on Apple Silicon** | No API keys. No cloud. Runs on M1/M2/M3/M4 via MLX with MPS acceleration. |

---

## 🧩 Reasoning Modes Explained

### 🟢 Commonsense — Simple, direct queries
> *"How do I reverse a list in Python?"*

Single-topic, low ambiguity. Retrieve top-5 chunks, generate a direct answer. Reasoning trace is minimal.

### 🟡 Adaptive — Multi-aspect queries
> *"What are the tradeoffs between Redis and Memcached for session storage?"*

Decomposes into parallel sub-queries for each aspect. Retrieves independently, merges contexts, generates a structured comparison addressing each sub-question in order.

### 🔴 Strategic — Hierarchical, complex queries
> *"What are best practices for database indexing across OLTP, OLAP, and time-series use cases?"*

Builds a **retrieval tree**: broad query → category identification → per-category retrieval → cross-category synthesis. This is the pipeline's core differentiator.

```
Broad query: "database indexing best practices"
     ├── Category: OLTP → retrieve → specific facts
     ├── Category: OLAP → retrieve → specific facts
     └── Category: Time-series → retrieve → specific facts
              ↓
     Synthesise across all branches → unified answer
```

---

## 📦 Dataset

**Source:** [`HuggingFaceH4/stack-exchange-preferences`](https://huggingface.co/datasets/HuggingFaceH4/stack-exchange-preferences)

| Property | Value |
|---|---|
| Total questions | 50,000 (CS/SO subset) |
| High-quality chunks | **86,712** (score ≥ 3, max 3 answers/question) |
| Embedding dimension | 768 (bge-base-en-v1.5) |
| Fine-tuning pairs | 49,781 Q&A pairs |

This dataset is uniquely well-suited because it provides **free human preference supervision** (upvotes, accepted answers) that powers the re-ranker — no additional annotation required.

---

## 📊 Results

### LoRA Fine-tuning — Validation Loss

| Checkpoint | Val Loss | Notes |
|---|---|---|
| Baseline (iter 1) | 3.357 | Untrained |
| iter 400 | 1.945 | Early convergence |
| **iter 1600** | **1.693** | ✅ Best checkpoint |
| iter 2000 | 2.199 | Slight overfitting |

**Total loss drop: −1.664 (49.6% reduction)**

### Base vs. Fine-tuned — 5 Query Evaluation

| Query | Base | Fine-tuned | Winner |
|---|---|---|---|
| Reverse a list in Python | Terse lambda, no code block | Full function + comments + markdown | ✅ Fine-tuned |
| `==` vs `is` in Python | No answer (retrieval miss) | No answer (retrieval miss) | Tie |
| Segfault in C | Verbose, wordy | Clean, direct diagnosis | ✅ Fine-tuned |
| `git rebase` explanation | Leaks raw SO URL into answer | Paraphrases cleanly, no URL | ✅ Fine-tuned |
| `async/await` in Python | No answer (retrieval miss) | No answer (retrieval miss) | Tie |

**Fine-tuned wins 3/5 queries.** The 2 ties are retrieval coverage gaps, not generation failures.

---

## 🚀 Quickstart

### Prerequisites

- macOS with Apple Silicon (M1/M2/M3/M4)
- Python 3.9+
- 16 GB RAM minimum (24 GB+ recommended for fine-tuning)

### 1. Install dependencies

```bash
git clone https://github.com/Rushirajsinh8905/Reasoning-RAG.git
cd Reasoning-RAG/reasoning-rag
pip install -r requirements.txt
```

### 2. Build the indices

```bash
# Preprocess Stack Exchange data into clean chunks
python3 src/ingestion/preprocess.py

# Build dense vector index (FAISS, bge-base-en-v1.5, MPS accelerated)
python3 src/retrieval/dense_index.py

# Build sparse BM25 index
python3 src/retrieval/sparse_index.py
```

### 3. Run the interactive demo

```bash
# Base Gemma-2-2B-IT
python3 src/demo.py

# With LoRA adapter (fine-tuned — recommended)
python3 src/demo.py --adapter outputs/gemma-2-2b-it-mlx-lora-v2/0001600_adapters.safetensors
```

### 4. Compare base vs. fine-tuned

```bash
python3 src/evaluation/compare_demo.py \
    --adapter outputs/gemma-2-2b-it-mlx-lora-v2/0001600_adapters.safetensors
```

### 5. Fine-tune from scratch (optional, overnight)

```bash
python3 src/train_mlx.py --skip-data-prep

# Resume from a checkpoint
python3 src/train_mlx.py --skip-data-prep \
    --resume-adapter-file outputs/.../0001600_adapters.safetensors
```

---

## 🗂️ Project Structure

```
Reasoning-RAG/
├── README.md                          ← You are here
├── README_EndToEnd_Protocol.md        ← Full system architecture & design decisions
├── README_OrderedSteps.md             ← Step-by-step implementation guide
└── reasoning-rag/
    ├── src/
    │   ├── demo.py                    # Interactive CLI demo
    │   ├── train_mlx.py               # LoRA fine-tuning via MLX
    │   ├── train.py                   # PyTorch training fallback
    │   ├── generation/
    │   │   └── generator.py           # FinalGenerator (MLX + PyTorch)
    │   ├── retrieval/
    │   │   ├── dense_index.py         # FAISS index builder
    │   │   ├── sparse_index.py        # BM25 index builder
    │   │   └── hybrid_search.py       # RRF fusion + cross-encoder reranker
    │   ├── reasoning/                 # Query classifier & reasoning path router
    │   ├── ingestion/
    │   │   └── preprocess.py          # Stack Exchange → clean JSONL chunks
    │   └── evaluation/
    │       └── compare_demo.py        # Base vs fine-tuned side-by-side
    ├── index/
    │   ├── dense.faiss                # 86,712-vector FAISS index (768-dim)
    │   ├── bm25.pkl                   # Serialised BM25 index
    │   └── metadata.json             # Chunk metadata (score, accepted, domain)
    ├── data/
    │   └── processed_dataset.jsonl   # 86,712 cleaned & chunked Q&A pairs
    ├── outputs/
    │   └── gemma-2-2b-it-mlx-lora-v2/
    │       └── 0001600_adapters.safetensors  # Best LoRA checkpoint
    ├── assets/
    │   └── val_loss_lora.png          # Training loss curve
    ├── configs/                       # Model names, thresholds, hyperparameters
    └── requirements.txt
```

---

## 🤖 Models

| Role | Model | Notes |
|---|---|---|
| **Generator** | `google/gemma-2-2b-it` | Run via MLX on Apple Silicon |
| **Dense Embeddings** | `BAAI/bge-base-en-v1.5` | 768-dim, MPS accelerated |
| **Re-ranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder for precise relevance |
| **Query Classifier** | `google/flan-t5-base` | Classifies reasoning type from query |

---

## 📐 Evaluation Metrics

| Dimension | Metric | Benchmark |
|---|---|---|
| Retrieval quality | NDCG@10, Recall@5 | Held-out 5,000 Q&A pairs |
| Generation quality | ROUGE-L, BERTScore | Accepted answers as gold standard |
| Reasoning quality | Human eval on trace | 200 sampled queries |
| Re-ranker calibration | Accepted-answer recall@5 | Dataset labels |

---

## 📋 Companion Documentation

| Document | Purpose |
|---|---|
| [`README_EndToEnd_Protocol.md`](README_EndToEnd_Protocol.md) | Full system philosophy, all 7 architecture layers, design decisions, and evaluation protocol |
| [`README_OrderedSteps.md`](README_OrderedSteps.md) | Concrete phase-by-phase implementation guide with code, validation checkpoints, and completion checklist |

---

## 🙏 Acknowledgements

- **HuggingFace** — `stack-exchange-preferences` dataset and model hub
- **Apple MLX team** — local LLM inference and LoRA on Apple Silicon
- **BAAI** — `bge-base-en-v1.5` embedding model
- **UKP Lab** — `ms-marco-MiniLM-L-6-v2` cross-encoder

---

<div align="center">
<sub>Built with ❤️ · Runs 100% locally · No cloud, no API keys</sub>
</div>
