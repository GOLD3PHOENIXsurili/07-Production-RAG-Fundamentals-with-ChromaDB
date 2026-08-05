# 📚 Project 07 — Production RAG Fundamentals with ChromaDB

> Learn how Retrieval-Augmented Generation (RAG) actually works by building
> a real semantic search pipeline with **Sentence Transformers**,
> **ChromaDB**, and the **Groq LLM** — chunking, embeddings, a vector
> database, similarity search, and retrieval, all wired together from
> scratch.

This is Project 7 in a self-taught AI Agents / AI Engineering roadmap. It
is the direct answer to the question Project 6 ended on:

> *"Why send the entire PDF every time?"*

```
Project 3 → Conversation Memory
Project 5 → Streaming + Memory combined
Project 6 → Naive Context Injection (send the WHOLE document, every time)
Project 7 → Chunking + Embeddings + Vector DB + Similarity Search  ← you are here
```

---

# Production RAG with ChromaDB — Chunking, Embeddings & Vector Search

A Retrieval-Augmented Generation (RAG) pipeline for chatting with a PDF,
built from first principles: text extraction, chunking, embedding
generation with Sentence Transformers, vector storage and approximate
nearest-neighbor search with ChromaDB, and grounded answer generation
with an LLM.

This document explains not just *how to run* the system, but *how it
works internally* — the algorithms, data structures, and trade-offs
involved — at a level useful both to someone learning RAG for the first
time and to someone who wants to be able to defend these design decisions
in a system-design interview.

---

## Table of Contents

1. [Problem statement](#1-problem-statement)
2. [System architecture](#2-system-architecture)
3. [End-to-end algorithm](#3-end-to-end-algorithm)
4. [Chunking](#4-chunking)
5. [Embeddings](#5-embeddings)
6. [ChromaDB internals](#6-chromadb-internals)
7. [Approximate nearest-neighbor search](#7-approximate-nearest-neighbor-search)
8. [Retrieval and prompt construction](#8-retrieval-and-prompt-construction)
9. [Complexity analysis](#9-complexity-analysis)
10. [Design trade-offs](#10-design-trade-offs)
11. [Failure modes](#11-failure-modes)
12. [Setup](#12-setup)
13. [Usage](#13-usage)
14. [Project structure](#14-project-structure)
15. [Extending this system](#15-extending-this-system)

---

## 1. Problem statement

An LLM's knowledge is fixed at training time and bounded by its context
window at inference time. To answer questions about an arbitrary document,
one of two things must happen:

1. **Fine-tune** the model on the document — expensive, slow, and
   impractical for a document that changes or for a one-off query.
2. **Inject relevant context** into the prompt at inference time — cheap,
   instant, and requires no model training.

The naive version of (2) is to inject the *entire* document into every
prompt. This works until the document exceeds the model's context window
or the provider's per-request token limit, and it is wasteful even when
it does fit: a 300-page document contains, at most, a few paragraphs
relevant to any single question, yet the naive approach pays the token
cost of all 300 pages on every request.

**RAG solves this by treating context injection as a search problem
rather than a "send everything" problem**: index the document once,
retrieve only the top-k relevant fragments per query, and inject only
those fragments into the prompt.

```
Naive context injection            Retrieval-Augmented Generation
────────────────────────            ───────────────────────────────
Document                            Document
   │                                    │
   ▼                                    ▼
Entire document text                Chunk → Embed → Index (once)
   │                                    │
   ▼                                    ▼
LLM (every query)                   Query → Embed → Search → Top-K
                                         │
                                         ▼
                                     LLM (every query, small input)
```

The rest of this document is about the right-hand side.

---

## 2. System architecture

RAG decomposes into two pipelines that execute at different times and at
different frequencies. Conflating them is a common source of bugs (see
§11), so the separation is treated as a first-class design constraint
here, not an implementation detail.

### Indexing pipeline — executes once per document

```
PDF
 │
 ▼
Text Extraction (pypdf)
 │
 ▼
Chunking (fixed-size, with overlap)
 │
 ▼
Embedding Generation (Sentence Transformer, batched)
 │
 ▼
Vector Storage (ChromaDB collection)
```

### Query pipeline — executes once per user question

```
User Question
 │
 ▼
Embedding Generation (same model, same vector space)
 │
 ▼
Approximate Nearest-Neighbor Search (ChromaDB)
 │
 ▼
Top-K Chunk Retrieval
 │
 ▼
Prompt Construction (system prompt + retrieved chunks + question)
 │
 ▼
LLM Inference (streamed)
 │
 ▼
Answer
```

The cost asymmetry between these two pipelines is the entire point of
this architecture: indexing is O(document size) and paid once; querying
is O(log n) (with an ANN index — see §7) and paid per question,
independent of document size.

---

## 3. End-to-end algorithm

At a systems level, ignoring library-specific syntax:

```
INDEX(document):
    text        = extract_text(document)
    chunks      = split(text, chunk_size, overlap)
    embeddings  = embed_model.encode(chunks)          # batched
    vector_db.upsert(ids, embeddings, documents=chunks)

QUERY(question, k):
    q_embedding = embed_model.encode([question])
    results     = vector_db.query(q_embedding, top_k=k)
    context     = join(results.documents)
    prompt      = system_prompt + context + question
    return llm.generate(prompt, stream=True)
```

Two properties worth internalizing:

- `INDEX` and `QUERY` use the **same embedding model** — mixing models
  (or even different versions of the same model) produces vectors in
  incompatible spaces, and similarity scores become meaningless.
- `QUERY` never re-touches the raw document or re-runs `INDEX`. Everything
  it needs was precomputed during indexing.

---

## 4. Chunking

### Why chunk at all

Embedding models have a maximum input length, and — independent of that
limit — retrieval precision degrades as chunks grow larger, because a
large chunk's embedding is an average over many, possibly unrelated,
ideas ("semantic dilution"). Smaller, more focused chunks produce
embeddings that represent a single coherent idea, which is what makes
retrieval precise.

### Strategy used here: fixed-size character chunking with overlap

```python
CHUNK_SIZE = 500   # characters
OVERLAP    = 100   # characters
```

```
Document text (N characters)
[0 ────────────── 500]
              [400 ────────────── 900]
                            [800 ────────────── 1300]
```

Each window advances by `CHUNK_SIZE - OVERLAP` characters, so consecutive
chunks share a `OVERLAP`-character boundary region.

**Why overlap matters:** without it, a sentence (or a mathematical
statement, or a definition) that straddles a cut point is split across
two chunks, and neither chunk's embedding fully represents the idea:

```
No overlap:
  Chunk i:    "...the controller guarantees convergence within"
  Chunk i+1:  "finite time using a data-driven adaptive law..."

With overlap:
  Chunk i:    "...the controller guarantees convergence within
               finite time using a data-driven"
  Chunk i+1:  "convergence within finite time using a data-driven
               adaptive law..."
```

With overlap, at least one chunk contains the full idea intact.

### Why this strategy is naive, and what production systems do instead

Character-count chunking has no notion of sentence, paragraph, or section
boundaries — it will cut mid-word if the character count lands there.
Production systems typically chunk on structural or semantic boundaries
instead:

| Strategy | Boundary respected | Cost |
|---|---|---|
| Fixed character count (used here) | None | O(n), trivial |
| Sentence-aware / recursive splitting | Sentences, paragraphs | O(n), needs a sentence tokenizer |
| Token-aware splitting | Model's actual tokenizer | O(n), avoids truncation mismatches between chunking and the embedding model's tokenizer |
| Semantic chunking | Topic/embedding-similarity shifts | O(n log n) or worse — requires embedding sentences first to detect topic boundaries |
| Layout-aware (PDF-specific) | Headings, sections, tables | Requires a document layout parser, not just raw text |

Chunk size and overlap are hyperparameters with a direct precision/recall
trade-off: smaller chunks improve precision (each embedding represents
one focused idea, so a false-positive match on an unrelated topic is
less likely) but hurt recall (an answer that spans multiple sentences may
not fit in any single chunk); larger chunks do the reverse. There's no
universally correct value — it's tuned against the retrieval evaluation
metrics in §9.

---

## 5. Embeddings

### Definition

An embedding is a function `f: text → R^d` that maps a piece of text to a
dense vector in `d`-dimensional space, trained such that semantically
similar text maps to nearby vectors and dissimilar text maps to distant
vectors.

```
"The cat is sleeping"  → [0.18, -0.52, 0.73, ..., -0.31]   (384-dim)
"The dog is sleeping"  → [0.21, -0.48, 0.69, ..., -0.29]   (close to above)
"Stock prices rose"    → [0.91,  0.03, -0.66, ...,  0.44]  (far from both)
```

### Model used: `all-MiniLM-L6-v2` (Sentence Transformers)

| Property | Value |
|---|---|
| Output dimensionality | 384 |
| Max input tokens | 256 (longer input is truncated) |
| Architecture | 6-layer distilled BERT, mean-pooled |
| Runs | Locally, CPU or GPU, no API call |
| Trained objective | Contrastive learning on sentence-pair similarity |

### Why this model, and the trade-off it represents

| | Local model (used here) | Hosted embedding API |
|---|---|---|
| Latency | No network round-trip | Network round-trip per batch |
| Cost | Free, one-time compute | Per-token billing |
| Quality / dimensionality | Lower-dimensional, less training data than large hosted models | Typically higher-dimensional, trained on more data |
| Operational dependency | None | Requires API availability, rate limits apply |
| Reproducibility | Fully deterministic, versioned locally | Model version can change server-side without notice |

Dimensionality itself is a trade-off: higher-dimensional embeddings can
encode more nuance but cost more to store and compare (storage and
distance-computation cost both scale linearly with `d`); 384 dimensions
is a reasonable middle ground for a learning-scale corpus.

### Critical invariant

The same model (and the same model version/checksum) must be used to
embed both the corpus at index time and the query at search time. Vector
spaces are not portable across models — comparing a vector from model A
against vectors from model B produces numerically valid but semantically
meaningless similarity scores.

---

## 6. ChromaDB internals

ChromaDB is an embedding database: a system purpose-built to store
vectors alongside their source text and metadata, and to answer "find me
the k vectors closest to this query vector" efficiently.

### Data model

A **collection** is ChromaDB's unit of organization — conceptually
analogous to a table. Each record in a collection has four parts:

| Field | Purpose |
|---|---|
| `id` | Unique identifier for the chunk |
| `embedding` | The dense vector (must match the collection's configured dimensionality) |
| `document` | The original chunk text, returned alongside search results |
| `metadata` (optional) | Structured fields — page number, section, source filename — usable as query filters |

```python
collection.add(
    ids=chunk_ids,
    embeddings=chunk_embeddings,
    documents=chunk_texts,
)

results = collection.query(
    query_embeddings=[question_embedding],
    n_results=k,
)
```

### Distance metric

ChromaDB supports multiple distance functions, configured per collection:

| Metric | Formula (conceptually) | Use case |
|---|---|---|
| **Cosine similarity** (default in most Sentence Transformer workflows) | Angle between vectors, magnitude-independent | Standard for text embeddings — captures direction (meaning), not vector length |
| **L2 (Euclidean)** | Straight-line distance | Sensitive to vector magnitude — meaningful only if embeddings are normalized |
| **Inner product (dot product)** | Raw dot product | Fastest to compute; equivalent to cosine similarity if vectors are pre-normalized to unit length |

For normalized embeddings (unit vectors), cosine similarity and inner
product ranking are mathematically equivalent — many systems normalize
once at embedding time and then use the cheaper dot product at query
time, avoiding a per-query normalization cost.

### Persistence

ChromaDB can run in-memory (ephemeral, lost on process exit) or with a
persistent client backed by local storage (`db/` in this project) using
SQLite for metadata and a binary format for the vector index — meaning
the indexing pipeline (§2) doesn't need to re-run every time the
application starts, only when the source document changes.

### Why a vector database instead of a regular database or an array

A relational database's indexes (B-trees, hash indexes) are built for
exact-match or range queries on scalar values — they have no mechanism
for "find the nearest point in 384-dimensional space." A naive in-memory
array with a linear scan *can* answer that query correctly, but it does
so in O(n·d) time — see §7 for why that doesn't scale, and why ChromaDB
uses an approximate index instead.

---

## 7. Approximate nearest-neighbor search

### The exact problem

Given a query vector `q` and `n` stored vectors, find the `k` vectors
with the smallest distance to `q`.

**Brute-force exact solution:** compute the distance from `q` to every
stored vector, sort, take the top `k`. This is correct but costs `O(n·d)`
per query — for a corpus of a few thousand chunks this is fine; for
millions of chunks (or thousands of queries per second) it becomes the
system's bottleneck.

### The approximate solution: HNSW

ChromaDB uses **HNSW (Hierarchical Navigable Small World graphs)** as its
default index structure — the same algorithm used by most production
vector databases (Pinecone, Weaviate, Qdrant, FAISS's `HNSWFlat`).

Conceptually, HNSW builds a multi-layer graph over the stored vectors:

```
Layer 2 (sparse)     ●───────────────●
                       \             /
Layer 1 (denser)      ●───●───●───●───●
                       |   |   |   |   |
Layer 0 (all points)  ●─●─●─●─●─●─●─●─●─●─●
```

- The top layer is sparse, containing a small subset of points with
  long-range connections — this lets a search jump close to the target
  region quickly.
- Each lower layer is progressively denser, refining the search.
- A query starts at the top layer, greedily walks toward the closest
  neighbor at each layer, then descends — narrowing in on the true
  nearest neighbors without ever touching the full dataset.

This trades a small amount of accuracy (it's *approximate* — it can
occasionally miss the true nearest neighbor in favor of a very close one)
for a large speed win: **query time is roughly `O(log n)`** instead of
`O(n)`, at the cost of extra memory for the graph structure and
`O(n log n)` one-time index build cost.

### Why "approximate" is an acceptable trade-off here

RAG retrieval doesn't require the mathematically exact top-k — it
requires *relevant* chunks. A near-neighbor that HNSW returns instead of
the true nearest neighbor is, in practice, still semantically close
enough to be useful. This is a recall/latency trade-off explicitly chosen
in exchange for scalability, and it's a very common one to be asked to
articulate in a system-design interview: *exact nearest neighbor doesn't
scale past a few thousand-to-million vectors; approximate methods (HNSW,
IVF, product quantization) are what make vector search viable at scale.*

---

## 8. Retrieval and prompt construction

Once the top-k chunks are retrieved, they're concatenated and injected
into the prompt exactly like Project 6's context injection — the
difference is *what* gets injected, not the injection mechanism itself:

```
System Prompt:
    "Answer only using the provided context. If the answer isn't
     present, say so explicitly."

Context:
    [Chunk 3] ...
    [Chunk 41] ...
    [Chunk 12] ...

Question:
    "What is the output tuning factor?"
```

This keeps the prompt small — typically a few hundred to a couple
thousand tokens, regardless of the source document's total length — and
grounds the model's answer in only the retrieved material, preserving the
hallucination-prevention property from the naive context-injection
version while removing its scalability problem.

---

## 9. Complexity analysis

| Operation | Naive context injection (Project 6) | This project (RAG) |
|---|---|---|
| Per-query token cost | O(document size) | O(k · chunk size), constant w.r.t. document size |
| Per-query latency | Grows with document size | Dominated by O(log n) ANN search + small LLM call |
| One-time indexing cost | None | O(document size) for extraction + chunking + embedding |
| Storage overhead | None | O(n · d) for n chunks, d-dimensional embeddings |
| Scalability ceiling | Model's context window | Bounded by vector index capacity, not context window |

**Retrieval quality metrics** (used to evaluate whether the top-k chunks
are actually the right ones, independent of the LLM's final answer):

- **Recall@k** — of all chunks that are truly relevant to a query, what
  fraction appear in the top-k retrieved?
- **Precision@k** — of the k retrieved chunks, what fraction are
  actually relevant?
- **Mean Reciprocal Rank (MRR)** — for the first relevant result, the
  average of `1 / rank` across queries — rewards relevant results
  appearing earlier, not just present somewhere in the top-k.

These are the metrics a production RAG evaluation harness would track
before and after any change to chunking strategy, embedding model, or `k`.

---

## 10. Design trade-offs

| Decision | Choice made here | Alternative | Trade-off |
|---|---|---|---|
| Chunking | Fixed character count + overlap | Sentence/semantic/layout-aware | Simplicity vs. boundary awareness |
| Embedding model | Local Sentence Transformer | Hosted embedding API | Cost/latency/reproducibility vs. embedding quality |
| Vector index | ChromaDB (HNSW, approximate) | Brute-force exact search | Scalability vs. exact recall |
| Retrieval | Single-shot top-k | Re-ranking, hybrid (BM25 + vector) | Simplicity vs. precision |
| Prompt construction | Static top-k concatenation | Agentic / iterative retrieval | Predictable cost vs. adaptive depth |

None of these choices are wrong for a learning-scale project — they're
the same trade-offs a production system makes, just resolved in favor of
simplicity and transparency rather than maximum retrieval quality.

---

## 11. Failure modes

Understanding *why* retrieval can return a wrong or incomplete answer is
as important as understanding the happy path.

**Mid-boundary chunk splits.** Character-count chunking can cut a
sentence or definition in half, so neither resulting chunk's embedding
fully represents the idea it contains — reducing the odds either one
ranks highly for a query about that idea.

**Rank ≠ relevance.** Approximate nearest-neighbor search returns the
vectors *closest* to the query embedding — closeness in vector space
correlates with, but doesn't guarantee, being the single best answer to
the question. The most relevant chunk can rank below a merely-adjacent
one.

**Fixed top-k visibility.** If the correct answer isn't present in any of
the k retrieved chunks, the LLM has no way to find it — it will (and,
per the system prompt, should) report that the answer isn't in the
document, even if the answer does exist elsewhere in the source. This is
a *correct* refusal given the information the model was given, not a
hallucination.

**Vector space mismatch.** Embedding the query with a different model (or
model version) than was used to embed the corpus silently produces
meaningless similarity scores — no error is raised, but every ranking is
wrong.

**Memory accumulation across queries.** If retrieval results are appended
to a growing conversation-history list per-turn (rather than being
retrieved fresh per query, as in this design), the prompt grows with
every question, eventually exceeding the context window — the same
failure mode covered in Project 6's naive context-injection design,
resurfacing if retrieval and memory are combined carelessly.

---

## 12. Setup

```bash
git clone <repository-url>
cd production-rag-with-vector-database

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

`requirements.txt`:

```
openai
python-dotenv
pypdf
chromadb
sentence-transformers
```

Create a `.env` file:

```env
GROQ_API_KEY=your_api_key_here
```

---

## 13. Usage

```bash
python main.py
```

On first run: the embedding model downloads and loads, a file picker
opens for PDF selection, and the indexing pipeline (§2) runs once. After
that, ask questions in a loop:

```
Ask a question about the PDF: What is the proposed method?
Ask a question about the PDF: Explain the main theorem.
Ask a question about the PDF: exit
```

Set `DEBUG = True` in the script to print retrieved chunks alongside each
answer — useful for diagnosing the failure modes in §11 against your own
document.

---

## 14. Project structure

```
production-rag-with-vector-database/
├── main.py             # indexing + retrieval + generation pipeline
├── requirements.txt
├── .env.example
├── README.md
└── db/                  # ChromaDB persistent storage (created on first run)
```

---

## 15. Extending this system

Each limitation in §11 maps to a concrete, well-studied fix:

| Limitation | Fix | Adds |
|---|---|---|
| Naive chunk boundaries | Sentence-aware / recursive / token-aware chunking | Structural awareness of the source text |
| Rank ≠ relevance | Re-ranking (cross-encoder over the top-N candidates) | A second, more expensive but more accurate relevance pass |
| No source attribution | Metadata (page numbers, section headers) | Ability to cite where an answer came from |
| Semantic-only search misses exact terms | Hybrid search (BM25 + vector search) | Keyword precision alongside semantic recall |
| Static single retrieval | Agentic RAG | The model can decide to retrieve again, refine the query, or query a different index |

Each of these is a self-contained, incremental improvement over the
pipeline described here — none of them require rearchitecting the core
indexing/retrieval split in §2.
