# Hybrid RAG — Finance

**BM25 + dense vector search, fused with Reciprocal Rank Fusion (RRF), over SEC 10-K filings — evaluated against [FinanceBench](https://github.com/PatronusAI/financebench).**

A side project built alongside a search engine study: implement hybrid retrieval from scratch (no heavy RAG framework), then compare retrieval quality against the published FinanceBench benchmark using **recall@5** and **MRR**.

---

## Why hybrid search?

Single-retrieval strategies have complementary failure modes:

| Retriever | Strength | Weakness |
|-----------|----------|----------|
| **BM25** (lexical) | Exact keyword matches — tickers, dollar amounts, fiscal years ("FY2018", "10-K") | Misses semantic paraphrases |
| **Dense vectors** | Semantic similarity — concepts, synonyms, paraphrased questions | Weak on rare exact terms and identifiers |
| **Hybrid (RRF)** | Combines both rankings without score normalization | — |

Finance questions stress both: *"What is the FY2018 capital expenditure amount (in USD millions) for 3M?"* needs exact term matching; conceptual questions need embeddings. Fusing the two ranking lists with **RRF** gets the best of both.

---

## Pipeline

```
┌─────────────┐     ┌──────────────────┐     ┌───────────────────┐
│  10-K PDFs  │ --> │  Parse + tag     │ --> │  pages_db.json    │
│  (PyMuPDF)  │     │  per-page text   │     │  + embed_db.npy   │
└─────────────┘     │  w/ metadata     │     │  (MiniLM vectors) │
                    └──────────────────┘     └─────────┬─────────┘
                                                       │
                     ┌─────────────────────────────────┤
                     ▼                                 ▼
             ┌──────────────┐                 ┌──────────────────┐
             │ BM25Okapi    │                 │ Dense vector     │
             │ (stemmed,    │                 │ search (cosine   │
             │  tokenized)  │                 │  similarity)     │
             └──────┬───────┘                 └────────┬─────────┘
                    │ ranking list                     │ ranking list
                    └────────────┬────────────────────┘
                                 ▼
                        ┌────────────────┐
                        │  RRF fusion    │   score = Σ 1/(k + rank)
                        │   (k = 60)     │
                        └───────┬────────┘
                                ▼
                     final ranked pages (+ metadata filters)
```

### Steps

1. **Ingest** — each 10-K PDF is parsed page-by-page with PyMuPDF. Every page is stored with structured metadata:
   ```json
   { "text": "...", "company": "3M", "period": "2022", "doc": "10K", "page": 10 }
   ```
2. **Index (lexical)** — pages are lowercased, stemmed (NLTK Snowball), tokenized, and fed into `BM25Okapi`.
3. **Index (semantic)** — pages are embedded with `sentence-transformers/all-MiniLM-L6-v2` into a vector matrix (`embed_db.npy`).
4. **Retrieve** — a query runs through both retrievers; each produces a full ranking over the corpus.
5. **Fuse** — Reciprocal Rank Fusion merges both lists into a single robust ranking. Because RRF operates on *ranks* rather than raw scores, no score calibration is needed between the retrievers.
6. **Filter** — metadata (company / period / doc type) is available on every page for scoped retrieval.

---

## Dataset

Corpus: **5 SEC 10-K annual reports → 816 pages**

| Company | Fiscal Year | Pages |
|---------|------------|------:|
| 3M | 2018 | 160 |
| 3M | 2022 | 252 |
| Activision Blizzard | 2019 | 198 |
| Adobe | 2017 | 107 |
| Adobe | 2022 | 99 |

Evaluation set: **10 QA pairs** from the FinanceBench open-source subset (`financebench_open_source_distiled.jsonl`), each with question, gold answer, justification, and ground-truth evidence text for retrieval scoring.

---

## Repository structure

```
hybrid-rag-finance/
├── demo.ipynb                                    # full pipeline (parse → index → retrieve → fuse)
├── requirements.txt                              # pinned dependencies
├── datasets/
│   ├── pdfs/                                     # source 10-K filings
│   ├── data/
│   │   ├── pages_db.json                         # 816 parsed pages + metadata
│   │   └── embed_db.npy                          # precomputed MiniLM embeddings
│   └── financebench_open_source_distiled.jsonl   # eval questions (open-source subset)
└── .gitignore
```

---

## Getting started

**Requirements:** Python 3.13+ (see `requirements.txt`)

```bash
pip install -r requirements.txt
```

**Run:**

```bash
git clone https://github.com/Gui-Fernandes21/hybrid-rag-finance
cd hybrid-rag-finance
jupyter notebook demo.ipynb
```

The precomputed artifacts (`pages_db.json`, `embed_db.npy`) ship with the repo, so you can skip straight to the retrieval + fusion cells without re-parsing the PDFs. Re-run the *Parse PDFs* cell only if you add new filings to `datasets/pdfs/`.

---

## Roadmap

- [ ] Full evaluation harness — recall@5 and MRR across all 10 FinanceBench questions
- [ ] Compare BM25-only vs vector-only vs hybrid head-to-head
- [ ] Metadata filters applied pre-fusion (company/period scoping)
- [ ] Tune RRF constant `k`
- [ ] Larger corpus (more filings / more companies)

---

## Credits

- [FinanceBench](https://github.com/PatronusAI/financebench) — Patronus AI's benchmark for financial QA (dataset subset used here)
- [PyMuPDF](https://pymupdf.readthedocs.io/) — PDF text extraction (some parsing code derived from the official docs)
- [rank-bm25](https://github.com/dorianbrown/rank_bm25), [sentence-transformers](https://www.sbert.net/), [NLTK](https://www.nltk.org/)
