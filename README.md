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

## Table of Contents

1. [Why this project exists](#1-why-this-project-exists)
2. [The architecture](#2-the-architecture)
3. [Project structure](#3-project-structure)
4. [Technologies used](#4-technologies-used)
5. [Installation](#5-installation)
6. [Environment variables](#6-environment-variables)
7. [Running it](#7-running-it)
8. [Concept: Chunking](#8-concept-chunking)
9. [Concept: Chunk overlap](#9-concept-chunk-overlap)
10. [Concept: Embeddings](#10-concept-embeddings)
11. [Concept: Vector databases (ChromaDB)](#11-concept-vector-databases-chromadb)
12. [Concept: Similarity search](#12-concept-similarity-search)
13. [Concept: Semantic search vs. keyword search](#13-concept-semantic-search-vs-keyword-search)
14. [Two phases: Indexing vs. Retrieval](#14-two-phases-indexing-vs-retrieval)
15. [Case study: running this on a real research paper](#15-case-study-running-this-on-a-real-research-paper)
16. [Why the retrieval quality wasn't great — and why that's OK](#16-why-the-retrieval-quality-wasnt-great--and-why-thats-ok)
17. [Honest rating](#17-honest-rating)
18. [Current limitations](#18-current-limitations)
19. [Debugging: seeing what got retrieved](#19-debugging-seeing-what-got-retrieved)
20. [Good test questions for your own PDF](#20-good-test-questions-for-your-own-pdf)
21. [Roadmap: where this goes next](#21-roadmap-where-this-goes-next)
22. [License & author](#22-license--author)

---

## 1. Why this project exists

Project 6 proved the core idea behind document-aware AI: an LLM can answer
questions about a document if you paste the document's text into the
prompt (**context injection**). But it did this the most naive way
possible — by sending the *entire* PDF, every single time, for every
single question:

```
Paper (300 pages)
      │
      ▼
Entire Paper
      │
      ▼
     LLM
      │
      ▼
   Answer
```

That has real, measurable problems:

- ❌ **Slow** — more input tokens means more time before the model can
  even start answering
- ❌ **Expensive** — most APIs charge per token; you're paying to
  re-send the whole document for a question that might only need one
  paragraph
- ❌ **Wastes tokens** — most of a 300-page paper is irrelevant to any
  one question
- ❌ **Context window limits** — eventually the document alone won't
  fit, no matter how the prompt is written
- ❌ **Doesn't scale** — this approach falls apart completely past a
  few dozen pages

Project 7 solves this by sending **only the relevant paragraphs** instead
of the whole document. That one change — *retrieve first, then generate*
— is the entire idea behind **Retrieval-Augmented Generation (RAG)**, and
it's the architecture behind essentially every real "chat with your
documents" product you've used.

---

## 2. The architecture

RAG naturally splits into two separate pipelines that run at different
times: **indexing** (done once, when a document is loaded) and
**retrieval** (done every time a question is asked). Seeing them as one
long diagram makes the split clear:

```
                 PDF
                  │
                  ▼
          Extract Text
                  │
                  ▼
         Split into Chunks
                  │
                  ▼
      Generate Embeddings
                  │
                  ▼
       Store in ChromaDB
════════════════════════════════════ (indexing ends here — runs once)

           User Question
                  │
                  ▼
   Convert Question to Embedding
                  │
                  ▼
        Similarity Search
                  │
                  ▼
       Retrieve Top-K Chunks
                  │
                  ▼
       Build Context Prompt
                  │
                  ▼
              Groq LLM
                  │
                  ▼
          Stream Response
                  │
                  ▼
       (loop for next question — indexing is NOT repeated)
```

This is the single most important diagram in the whole project. Compare it
to Project 6's:

```
PROJECT 6                          PROJECT 7
──────────                          ──────────
Paper                                Paper
  │                                    │
  ▼                                    ▼
Entire Paper                         Chunks
  │                                    │
  ▼                                    ▼
 LLM                                Embeddings
                                       │
                                       ▼
                                    Vector DB
                                       │
                                       ▼
                                 Retrieve Top 3 Chunks
                                       │
                                       ▼
                                      LLM
```

Once you see this side by side, the reason Project 7 exists becomes
obvious: instead of showing the model *everything and hoping it finds the
answer*, you do the finding yourself, ahead of time, with math.

---

## 3. Project structure

```
07-Production-RAG-with-Vector-Database/
│
├── main.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
├── README.md
│
└── db/                  ← ChromaDB's persistent storage lives here
```

---

## 4. Technologies used

| Tool | Role |
|---|---|
| **Python** | Everything glues together here |
| **pypdf** | Extracts raw text from the PDF |
| **Sentence Transformers** (`all-MiniLM-L6-v2`) | Turns text into embeddings — runs locally, free, no API key |
| **ChromaDB** | Stores embeddings and performs similarity search |
| **Groq + OpenAI SDK** | Sends the final prompt (question + retrieved chunks) to the LLM and streams the answer |
| **Tkinter** | Native file picker for choosing a PDF |

### Why Sentence Transformers instead of an embeddings API?

| | OpenAI/Groq Embeddings API | Sentence Transformers (used here) |
|---|---|---|
| Quality | Higher, production-grade | Good enough for learning and small documents |
| Cost | Costs money per call | Free |
| Dependencies | Another external API | Runs entirely on your machine |
| Setup | Needs an API key | Needs nothing but a `pip install` |
| Best for | Production systems | Understanding what's actually happening |

Since the goal here is to *understand* embeddings rather than just consume
them as a black box, running the model locally — where you can watch it
download weights and generate vectors yourself — is the better teaching
choice. In a production project later, you'd likely swap this for a
hosted embedding API for better quality and scale.

---

## 5. Installation

```bash
git clone https://github.com/yourusername/07-Production-RAG-with-Vector-Database.git
cd 07-Production-RAG-with-Vector-Database

python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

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

---

## 6. Environment variables

Create a `.env` file:

```env
GROQ_API_KEY=your_api_key_here
```

Get a free key at [console.groq.com](https://console.groq.com).

---

## 7. Running it

```bash
python main.py
```

On first run, you'll see the embedding model download and load, then a
file picker opens — choose any PDF. The script extracts the text, splits
it into chunks, embeds every chunk, and stores them in ChromaDB. Once
that's done, you can start asking questions:

```
Ask a question about the PDF: What is the proposed controller?
Ask a question about the PDF: Explain Theorem 1.
Ask a question about the PDF: Summarize this paper.
Ask a question about the PDF: exit
```

Unlike Project 6, indexing (extract → chunk → embed → store) only happens
**once**, right after you pick the PDF — not on every question. Only
retrieval (embed the question → search → grab top chunks) repeats per
question, which is exactly why this scales so much better.

---

## 8. Concept: Chunking

An LLM (and a vector database) works far better with small, focused pieces
of text than with one giant blob. **Chunking** is the process of splitting
a long document into smaller pieces before doing anything else with it.

```
Entire PDF (25,000+ characters)
              │
              ▼
   ┌─────────┬─────────┬─────────┬─────────┐
   │ Chunk 1  │ Chunk 2  │ Chunk 3  │ Chunk 4  │  ...
   └─────────┴─────────┴─────────┴─────────┘
```

Why bother?

- **Smaller prompts** — you only ever send a handful of chunks to the
  LLM, not the whole document
- **Faster inference** — fewer tokens in, faster response
- **Lower cost** — you pay for far fewer tokens per question
- **Better retrieval granularity** — a vector database can only tell you
  "chunk 12 is the closest match," so the smaller and more focused each
  chunk is, the more precise that match can be

This project uses the simplest possible strategy: **fixed-size character
chunking** — cut the text every `CHUNK_SIZE` characters (e.g. 500), with
some overlap between consecutive chunks (see §9). It's easy to understand
and implement, but it has a real weakness worth knowing up front: it has
no idea what a sentence, paragraph, or heading is — it just counts
characters and cuts. §16 walks through exactly what that costs you in
practice.

---

## 9. Concept: Chunk overlap

If you chunk with zero overlap, you risk slicing a sentence — or an idea
— cleanly in half:

```
Without overlap:

Chunk 1: "...guarantees convergence within finite time. The proposed
           controller"
Chunk 2: "achieves this by using a data-driven adaptive law..."
```

Neither chunk alone fully explains *what* the controller achieves — the
sentence that connects them got split apart by an arbitrary character
count. Overlap fixes this by letting consecutive chunks share a small
window of text:

```
With overlap (e.g. 100 characters):

Chunk 1: "...guarantees convergence within finite time. The proposed
           controller achieves this by using a"
Chunk 2: "he proposed controller achieves this by using a data-driven
           adaptive law..."
```

Now the connecting sentence is fully present in at least one chunk. This
project uses `CHUNK_SIZE = 500` with `OVERLAP = 100` characters — a
reasonable, if imperfect, starting point (see §16 for where it still
falls short).

---

## 10. Concept: Embeddings

An **embedding** is a way of converting a piece of text into a list of
numbers (a *vector*) that represents its *meaning* — not its exact
wording.

```
"The cat is sleeping."
        │
        ▼ (Sentence Transformer)
[0.18, -0.52, 0.73, 0.09, ..., -0.31]     ← 384 numbers for all-MiniLM-L6-v2
```

The key property that makes this useful: **texts with similar meaning
produce vectors that are mathematically close together**, even if they
don't share any of the same words.

```
"The cat is sleeping"    ──► vector A
"The dog is sleeping"    ──► vector B     ← close to A (similar meaning)
"Stock prices rose today" ──► vector C    ← far from A and B (unrelated)
```

This is the entire trick that makes semantic search possible: instead of
matching exact words, you're comparing *meaning*, represented as
distances between points in space.

In this project, every chunk gets embedded once during indexing, and every
user question gets embedded fresh, every time it's asked, during
retrieval — using the exact same embedding model, so the vectors are
directly comparable.

---

## 11. Concept: Vector databases (ChromaDB)

Once you've embedded dozens (or thousands) of chunks, you need somewhere
to store all those vectors — and a fast way to search through them.

A **vector database** is built for exactly one job: given a new vector
(the embedded question), find the handful of stored vectors that are
closest to it, out of potentially millions, in milliseconds.

**ChromaDB** is a lightweight, beginner-friendly vector database that runs
entirely on your machine (no server, no account, no cost) and stores, for
every chunk:

| ID | Document (the chunk's text) | Embedding |
|---|---|---|
| 1 | "IEEE CONTROL SYSTEMS LETTERS..." | `[0.21, -0.44, ...]` |
| 2 | "control approach for vehicles..." | `[-0.83, 0.12, ...]` |
| 3 | "...ϱi(t) is defined as..." | `[0.05, 0.67, ...]` |

At query time, ChromaDB compares the question's embedding against every
stored vector and returns the closest matches — this is what "storing in
`db/`" is doing under the hood in this project's folder structure.

---

## 12. Concept: Similarity search

**Similarity search** is the actual math behind "find the closest
vectors." Instead of comparing words, you compare *distance* (or angle)
between vectors in high-dimensional space.

```
Question embedding
        │
        ▼
┌─────────────────────────┐
│      ChromaDB               │
│  [chunk 1 vector]  distance: 0.81  │
│  [chunk 2 vector]  distance: 0.14  │ ◄── closest
│  [chunk 3 vector]  distance: 0.22  │ ◄── close
│  [chunk 4 vector]  distance: 0.76  │
│  [chunk 5 vector]  distance: 0.63  │
└─────────────────────────┘
        │
        ▼
   Return Top-K (e.g. top 3)
   closest chunks
```

"Closest" is typically measured with **cosine similarity** (how aligned
two vectors' directions are) or **Euclidean distance** (straight-line
distance between the two points) — ChromaDB handles this calculation
internally, so you don't have to implement the math yourself, but it's
worth knowing that "search" here really does mean *geometry*, not text
matching.

---

## 13. Concept: Semantic search vs. keyword search

This is the single biggest reason RAG systems use embeddings instead of a
simple `Ctrl+F`-style search.

```
Keyword Search                     Semantic Search
───────────────                     ───────────────
User question                       User question
      │                                   │
      ▼                                   ▼
Find EXACT words                    Find SIMILAR MEANING
```

Example: the user asks *"How do vehicles communicate?"* but the paper's
actual heading is *"Vehicle-to-Vehicle Communication."*

- **Keyword search** ❌ may fail — "communicate" and "Communication" are
  close, but a rephrased question with genuinely different wording ("How
  do the vehicles talk to each other?") could miss entirely.
- **Semantic search** ✅ finds it — because the *meaning* of the question
  and the *meaning* of that section are close in vector space, regardless
  of exact word choice.

This is exactly why the "semantic search test" questions in §20 (rephrased
questions that avoid the paper's exact wording) are the best way to verify
your pipeline is actually doing meaningful retrieval and not just
accidentally matching keywords.

---

## 14. Two phases: Indexing vs. Retrieval

It's worth being explicit about which steps run **once** and which run
**on every question**, because this is the core efficiency win over
Project 6.

### Indexing phase (runs once, right after you pick a PDF)

```
PDF
 │
 ▼
Extract Text
 │
 ▼
Split into Chunks
 │
 ▼
Generate Embeddings
 │
 ▼
Store in Vector Database
```

### Retrieval phase (runs fresh, for every single question)

```
Question
 │
 ▼
Generate Question Embedding
 │
 ▼
Similarity Search
 │
 ▼
Retrieve Top-K Chunks
 │
 ▼
Build Context Prompt
 │
 ▼
LLM → Answer
```

In Project 6, *every* step ran on *every* question — including re-reading
and re-injecting the entire document. Here, the expensive part (reading
and embedding the whole document) happens exactly once, and each question
only pays the cost of a fast vector search plus a small prompt.

---

## 15. Case study: running this on a real research paper

Theory is easy to nod along to; a real run makes the trade-offs concrete.
Here's what actually happened testing this pipeline on a 5-page IEEE paper
on finite-time platooning control (25,845 characters → 65 chunks):

```
Ask a question about the PDF: What is finite-time control?

Retrieved Chunks
Chunk 1: "...control approach for vehicles subjected to external
          disturbances, utilizing a disturbance observer..."
Chunk 2: "...[10] semi and S. G. Nersesov, 'Finite-time coordination
          in multiagent systems...' Automatica, vol. 50..."
Chunk 3: "...rajectory is effectively observed and tracked within a
          finite time. Recently, based on MFAC theory, some results
          on finite-time control were given in [13] and [14]..."

Assistant: I couldn't find that information in the document.
```

```
Ask a question about the PDF: What is the output tuning factor?

Retrieved Chunks
Chunk 1: "...ϱi(t) is defined as: ϱi(t) = sign(p̄i(t))sign(v̄i(t))ϱcon_i..."
Chunk 2: "...output tuning factor ensures the coordinated tracking of
          position and velocity. Below, several assumptions..."
Chunk 3: "...The parameters involved in the FT-MFAC algorithm and the
          output tuning factor are set as follows: η=0.05, μ=10..."

Assistant: The output tuning factor is defined as:
ϱi(t) = sign(p̄i(t))sign(v̄i(t))ϱcon_i, where ϱcon_i is a positive
constant and ϱcon_i = ϱ+_i if sign(p̄i(t))sign(v̄i(t)) = 1, or
ϱ−_i if sign(p̄i(t))sign(v̄i(t)) = −1.
```

The second question worked great. The first one — a question whose answer
is genuinely present in the paper — failed. That gap is the most
important thing this project has to teach.

---

## 16. Why the retrieval quality wasn't great — and why that's OK

### Problem 1 — Character-based chunking cuts mid-sentence

Notice the first retrieved chunk in the case study starts with:

```
"...rajectory is effectively observed..."
```

— it starts mid-word ("*t*rajectory" got sliced). That's a direct symptom
of chunking by a fixed character count with no awareness of sentence or
paragraph boundaries: it will happily cut a sentence, a word, even a
number in half, wherever the 500th character happens to land.

### Problem 2 — The best-matching chunk wasn't ranked first

For *"What is finite-time control?"*, Chunk 3 — which actually mentions
*"finite-time control"* directly — was more relevant than Chunk 1, yet
Chunk 1 was returned first. Simple embedding + nearest-neighbor search
doesn't guarantee the most relevant result lands at the very top; it just
guarantees the top-K are the *closest*, not necessarily the *best*.

### Problem 3 — The LLM only ever sees the top 3 chunks

The prompt sent to the LLM was roughly `Chunk 1 + Chunk 2 + Chunk 3 +
Question`. If none of those three chunks happen to contain a clean
definition, the LLM has no way to answer — and correctly says so, exactly
as the Project 6 system prompt instructed it to. **That refusal is a
success, not a bug** — it means hallucination prevention is working
exactly as designed, even when retrieval itself came up short.

### Problem 4 — Fixed-size chunks split ideas in half

```
Chunk 12: "Finite-time control guar..."
Chunk 13: "...antees convergence."
```

Neither chunk alone contains the whole idea, so neither one is likely to
be judged "close" to a question about that idea — the meaning was
literally severed by an arbitrary character cutoff.

### The bigger picture

Real production systems (Google, OpenAI, Anthropic, and friends) don't
chunk by a raw character count. They chunk by paragraphs, headings,
sections, and semantic or token-aware boundaries — and layer additional
steps on top of raw vector search (re-ranking, hybrid search, metadata
filtering) to correct exactly the kind of mismatch seen above.

```
What this project builds            What real production RAG builds

PDF                                   PDF
 │                                     │
 ▼                                     ▼
Character Chunks                     Layout Parser
 │                                     │
 ▼                                     ▼
Embeddings                           Section Detection
 │                                     │
 ▼                                     ▼
Vector Search                        Paragraph Chunking
 │                                     │
 ▼                                     ▼
LLM                                   Metadata
                                       │
                                       ▼
                                     Embeddings
                                       │
                                       ▼
                                     Vector DB
                                       │
                                       ▼
                                     Retriever
                                       │
                                       ▼
                                     Re-ranker
                                       │
                                       ▼
                                     LLM
```

This project was never meant to nail retrieval quality on the first try —
it was built to teach *how a vector database and semantic search actually
work, end to end*. On that goal, it succeeds completely: you now
understand `embedding → vector → similarity search`, which is the
foundation every later improvement builds on.

---

## 17. Honest rating

| Lens | Rating | Why |
|---|---|---|
| **As a learning project** | 8.5 / 10 | You built every core piece of a real RAG pipeline yourself — chunking, embeddings, vector storage, similarity search, retrieval, and grounded generation — and you can see exactly where and why it falls short. |
| **As a production RAG system** | 4 / 10 | Naive character-based chunking, no re-ranking, no metadata, no hybrid search — all things a real deployed system needs. |

Both ratings are fine to hold at once. The gap between them *is the
syllabus* for Projects 8–12 (§21).

---

## 18. Current limitations

This project intentionally uses a simple implementation to teach the
fundamentals clearly, before adding complexity. Known limitations:

- Fixed character-based chunking (no sentence/paragraph awareness)
- No metadata (no page numbers, no section labels)
- No reranking of retrieved chunks
- No hybrid search (semantic search only — no exact keyword fallback)
- No persistent-indexing optimizations (re-embeds from scratch each run)
- Top-K retrieval is fixed and simple — no adaptive retrieval

---

## 19. Debugging: seeing what got retrieved

While building this, printing the retrieved chunks for every question was
essential for understanding *why* an answer was right or wrong (exactly
how the mismatches in §16 were diagnosed). Before pushing a project like
this to GitHub, it's worth gating that behind a flag so end users only see
the final answer, while you can still flip it on to inspect retrieval:

```python
DEBUG = True

...

if DEBUG:
    print("\nRetrieved Chunks\n")
    for i, chunk in enumerate(retrieved_chunks, start=1):
        print(f"Chunk {i}\n{'-'*60}\n{chunk}\n")
```

With `DEBUG = False`, the app looks polished for a demo or a portfolio;
with `DEBUG = True`, you get the exact diagnostic view used to write §16.

---

## 20. Good test questions for your own PDF

A useful way to stress-test a RAG pipeline on any document — swap in your
own PDF and try a spread like this:

**🟢 Easy — should definitely work**
What is the title of the paper? Who are the authors? What problem does it
solve? What is the main contribution?

**🟡 Medium — requires real retrieval from the methodology**
Explain the proposed method. What equations are introduced? What
assumptions are made? Explain a specific theorem or lemma by name.

**🔴 Hard — tests whether semantic search is actually working**
Explain the stability/convergence analysis. What is the proof of a named
theorem? How does the proposed method differ from prior work? What are
the limitations of the approach?

**🟣 Should return "I couldn't find that information"**
Questions about things a paper like this would plausibly *not* contain —
a training dataset, a GPU used, an accuracy percentage, a GitHub link, an
author's email. If your system confidently answers these anyway, that's a
hallucination-prevention failure worth investigating.

**🔥 Semantic search stress tests — best kind**
Ask the same underlying question using *different words* than the paper
uses. If these come back correct, your embeddings are doing real
semantic matching, not just accidentally overlapping keywords. e.g.
*"How do the vehicles communicate with each other?"*, *"Why is fast
convergence important here?"*, *"Compare this to traditional control
methods."*

**⭐ The best single test**
*"Explain this paper to me like I'm a first-year engineering student."*
This forces the retriever to pull from multiple chunks rather than one
lucky match — a strong signal of whether the whole pipeline works
together, not just one part of it.

---

## 21. Roadmap: where this goes next

Projects 1–6 taught how to *interact* with an LLM. Project 7 taught how to
*extend an LLM's knowledge efficiently*. Everything after this project
sharpens retrieval quality specifically:

| Project | Adds | Fixes |
|---|---|---|
| **8** | Sentence-aware / recursive / token-aware chunking | Chunks that cut mid-sentence or mid-idea (§16, Problems 1 & 4) |
| **9** | Metadata: page numbers, section labels, document source | No way to cite *where* an answer came from |
| **10** | Re-ranking | Top-K vectors that are "closest" but not "best" (§16, Problem 2) |
| **11** | Hybrid search (BM25 + vector search) | Cases where exact keyword matching would've done better than pure semantic similarity |
| **12** | Agentic RAG | A static single retrieval step — instead the LLM can decide to retrieve again, search a different document, or ask a follow-up question |

Each of these projects targets one specific weakness surfaced by this
project's honest 4/10 production-readiness score — nothing here is
theoretical; every future addition maps directly back to a concrete
failure you can point to in §16.

---

## 22. License & author

This project is licensed under the MIT License.

**Binay Kushwaha** — building AI Engineering projects from scratch, one
concept at a time.

⭐ If this helped you understand RAG, consider starring the repository.
