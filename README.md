# Hybrid RAG — Finance

**BM25 + dense vector search, fused with Reciprocal Rank Fusion (RRF) and scoped with metadata filters, over SEC 10-K filings. Evaluated on [FinanceBench](https://github.com/patronus-ai/financebench) with hit@5, recall@5 and MRR.**

A side project built alongside a search engine study: implement hybrid retrieval from scratch (no RAG framework), then measure whether it actually beats each retriever on its own.

---

## Results

10 FinanceBench questions, 816 pages, k = 5. A hit means the evidence page labelled by FinanceBench appears in the top 5.

| Method | Hit@5 | Recall@5 | MRR |
|---|---|---|---|
| BM25 only | 0/10 | 0.00 | 0.02 |
| Vector only | **4/10** | **0.30** | **0.29** |
| Hybrid (RRF) | 0/10 | 0.00 | 0.07 |
| Hybrid (RRF) + metadata filters | 4/10 | 0.30 | 0.22 |

### What this shows

- **Hybrid did worse than vector search alone.** RRF with equal weights rewards pages that *both* retrievers rank reasonably well. A page ranked #2 by vectors and #400 by BM25 scores 1/62 + 1/460 ≈ 0.018, while a page ranked #30 by both scores 2/90 ≈ 0.022 and wins. When one retriever has almost no signal, fusing it in pulls the good one down. Fusion only helps when both retrievers carry signal.
- **BM25 struggles on these questions** because they use different words from the filings: the question asks for "capital expenditure", the cash flow statement says "Purchases of property, plant and equipment". Exact keyword matching can't connect the two.
- **Metadata filters recover hybrid's hit rate** (0/10 → 4/10) by removing pages from other companies and other years, but its MRR stays below vector-only.

### Caveats

- **Small sample.** With 10 questions, one question moves hit@5 by 10 points, so treat differences of one or two questions as noise.
- **Oracle filters.** The company and period filters come from each question's labelled source document, so the filtered row is a best case. A real system would have to extract them from the question.

---

## Why hybrid search?

The two retrievers fail in different ways:

| Retriever | Strength | Weakness |
|-----------|----------|----------|
| **BM25** (lexical) | Exact terms: tickers, fiscal years ("FY2018"), line-item names | Misses paraphrases and synonyms |
| **Dense vectors** | Meaning: concepts, synonyms, paraphrased questions | Weak on rare exact terms and identifiers |
| **Hybrid (RRF)** | Merges both rankings without calibrating their scores | Only helps when both rankings are informative (see results) |

---

## Pipeline

```
┌─────────────┐     ┌──────────────────┐     ┌───────────────────┐
│  10-K PDFs  │ --> │  Parse + tag     │ --> │  pages_db.json    │
│  (PyMuPDF)  │     │  per-page text   │     │  + embed_db.npy   │
└─────────────┘     │  w/ metadata     │     │  (MiniLM vectors) │
                    └──────────────────┘     └─────────┬─────────┘
                                                       │
                          optional metadata filter (company + period)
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
                         final ranked pages
```

### Steps

1. **Ingest.** Each 10-K PDF is parsed page by page with PyMuPDF. Every page is stored with its metadata:
   ```json
   { "text": "...", "company": "3M", "period": "2022", "doc": "10K", "page": 10 }
   ```
   Page numbers are zero-indexed, matching FinanceBench's evidence pages.
2. **Index (lexical).** Pages are lowercased, split into letter and digit tokens (so "FY2018" becomes "fy" + "2018"), stripped of NLTK English stopwords, stemmed with NLTK Snowball, and indexed with `BM25Okapi`. Queries go through the same tokenizer.
3. **Index (semantic).** Raw page text is embedded with `sentence-transformers/all-MiniLM-L6-v2` into a vector matrix (`embed_db.npy`).
4. **Filter (optional).** Restrict the search to one company and period before ranking. Both retrievers search only the matching pages, reusing the stored embeddings.
5. **Retrieve.** The query runs through both retrievers, and each returns a full ranking.
6. **Fuse.** Reciprocal Rank Fusion merges the two rankings. It uses ranks rather than raw scores, so BM25 scores and cosine similarities never need to be put on the same scale.

---

## Evaluation

Four methods are run on every question: BM25 only, vector only, hybrid, and hybrid with metadata filters. Each returns a full ranking of pages, which is scored against the FinanceBench evidence pages:

| Metric | Meaning |
|---|---|
| **Hit@5** | Is at least one evidence page in the top 5? |
| **Recall@5** | What share of the evidence pages is in the top 5? (some questions cite several pages) |
| **MRR** | Mean of 1 / rank of the first evidence page found, over the full ranking |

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

Evaluation set: **10 questions** from the FinanceBench open-source sample, each with a gold answer and labelled evidence pages (`financebench_open_source_distiled.jsonl`, trimmed to the fields used in `extracted.json`).

---

## Repository structure

```
hybrid-rag-finance/
├── demo.ipynb                                    # full pipeline: parse → index → retrieve → fuse → evaluate
├── requirements.txt                              # pinned dependencies
├── datasets/
│   ├── pdfs/                                     # source 10-K filings
│   ├── data/
│   │   ├── pages_db.json                         # 816 parsed pages + metadata
│   │   └── embed_db.npy                          # precomputed MiniLM embeddings
│   ├── financebench_open_source_distiled.jsonl   # eval questions (FinanceBench open-source sample)
│   └── extracted.json                            # questions + evidence pages used by the evaluation
└── .gitignore
```

---

## Getting started

**Requirements:** Python 3.13+

```bash
git clone https://github.com/Gui-Fernandes21/hybrid-rag-finance
cd hybrid-rag-finance
pip install -r requirements.txt
python -m nltk.downloader stopwords
jupyter notebook demo.ipynb
```

The precomputed files (`pages_db.json`, `embed_db.npy`) ship with the repo, so you can skip the *Parse PDFs* cell and go straight to retrieval and evaluation. Re-run it only if you add filings to `datasets/pdfs/`.

---

## Roadmap

- [x] Evaluation harness: hit@5, recall@5 and MRR across the FinanceBench questions
- [x] Compare BM25 only, vector only and hybrid head to head
- [x] Metadata filters applied before fusion (company and period)
- [ ] Add a vector + filters row
- [ ] Weighted RRF: test lower weights for BM25
- [ ] Chunk pages for the embeddings (MiniLM reads only the first ~256 tokens of each page)
- [ ] Extract filters from the question text instead of using oracle filters
- [ ] More questions and filings for a less noisy evaluation
- [ ] Tune the RRF constant `k`
- [ ] Cross-encoder reranker on the top results

---

## Credits

- [FinanceBench](https://github.com/patronus-ai/financebench) by Patronus AI: questions, answers and evidence pages (open-source sample, non-commercial licence)
- [PyMuPDF](https://pymupdf.readthedocs.io/): PDF text extraction (parsing code partly derived from the official docs)
- [rank-bm25](https://github.com/dorianbrown/rank_bm25), [sentence-transformers](https://www.sbert.net/), [NLTK](https://www.nltk.org/)
