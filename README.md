# Hybrid RAG for Finance

Hybrid search over SEC 10-K filings: BM25 and vector search fused with Reciprocal Rank Fusion (RRF), with optional company and year filters. I evaluate it on [FinanceBench](https://github.com/patronus-ai/financebench) questions to see whether hybrid actually beats each retriever on its own.

I built it from scratch, without a RAG framework, as part of my study of search engines. It covers the retrieval half of RAG. Generating answers from the retrieved pages is on the roadmap.

---

## Results

10 FinanceBench questions over 816 pages. A hit means a page that FinanceBench labelled as evidence shows up in the top k results.

| Method | Hit@5 | Hit@10 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|---|
| BM25 only | 0/10 | 0/10 | 0.00 | 0.00 | 0.02 |
| Vector only | 4/10 | 5/10 | 0.30 | 0.45 | **0.29** |
| Hybrid (RRF) | 0/10 | 3/10 | 0.00 | 0.20 | 0.07 |
| Hybrid (RRF) + filters | 4/10 | **6/10** | 0.30 | 0.45 | 0.22 |

### What I found

**Vector search carried almost all the signal.** BM25 did barely better than chance. The questions and the filings use different words: a question asks for "capital expenditure", while the cash flow statement says "Purchases of property, plant and equipment". Keyword matching can't link the two.

**Plain hybrid did worse than vector search alone.** With equal weights, RRF favors pages that both retrievers rank fairly well. A page ranked #2 by vectors and #400 by BM25 scores 1/62 + 1/460 ≈ 0.018. A page ranked #30 by both scores 2/90 ≈ 0.022, so it wins. When one retriever has no signal, mixing it in drags the good one down. Hybrid search only helps when both retrievers bring something.

**Filters recovered most of the loss.** Searching only the right company and year brought hybrid level with vector search at k=5, and one question ahead at k=10. It still ranks the right page lower on average (MRR 0.22 vs 0.29), and one question out of ten is within the noise.

### Caveats

- 10 questions is a small sample. One question moves hit@k by 10 points.
- The filters come from each question's labelled source document, so the filtered row is a best case. A real system would have to read the company and year from the question.

---

## Why hybrid search?

BM25 and vector search tend to fail on different questions.

| Retriever | Good at | Weak at |
|-----------|---------|---------|
| **BM25** (keywords) | Exact terms, like tickers and fiscal years ("FY2018") | Paraphrases and synonyms |
| **Dense vectors** | Meaning, even when the wording differs | Rare exact terms and IDs |
| **Hybrid (RRF)** | Merging both rankings without putting their scores on one scale | Adds noise when one ranking is weak (see Results) |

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

1. **Ingest.** PyMuPDF reads each 10-K page by page, and every page is saved with its metadata:
   ```json
   { "text": "...", "company": "3M", "period": "2022", "doc": "10K", "page": 10 }
   ```
   Page numbers start at 0, the same as FinanceBench's evidence pages.
2. **Keyword index.** Pages are lowercased and split into words and numbers, so "FY2018" becomes "fy" and "2018". English stopwords are removed, the remaining words are stemmed with NLTK's Snowball stemmer, and the result goes into `BM25Okapi`. Queries use the same tokenizer.
3. **Vector index.** The raw page text is embedded with `sentence-transformers/all-MiniLM-L6-v2` and saved to `embed_db.npy`.
4. **Filter (optional).** Both retrievers search only the pages for one company and year. The stored embeddings are reused, so nothing gets re-embedded.
5. **Retrieve.** Each retriever returns a full ranking of the pages.
6. **Fuse.** RRF merges the two rankings using ranks only, so BM25 scores and cosine similarities never need to be on the same scale.

---

## Evaluation

Every question runs through four methods: BM25 only, vector only, hybrid, and hybrid with filters. Each method returns a full ranking, which is scored against the FinanceBench evidence pages.

| Metric | What it measures |
|---|---|
| **Hit@k** | Whether at least one evidence page is in the top k |
| **Recall@k** | The share of evidence pages in the top k (some questions cite several pages) |
| **MRR** | The average of 1 / rank of the first evidence page, over the full ranking |

---

## Dataset

5 SEC 10-K annual reports, 816 pages in total.

| Company | Fiscal year | Pages |
|---------|------------|------:|
| 3M | 2018 | 160 |
| 3M | 2022 | 252 |
| Activision Blizzard | 2019 | 198 |
| Adobe | 2017 | 107 |
| Adobe | 2022 | 99 |

The evaluation uses 10 questions from the FinanceBench open-source sample, each with a gold answer and labelled evidence pages. `financebench_open_source_distiled.jsonl` holds the original records, and `extracted.json` keeps only the fields the evaluation needs.

---

## Repository structure

```
hybrid-rag-finance/
├── demo.ipynb                                    # parse → index → retrieve → fuse → evaluate
├── requirements.txt                              # pinned dependencies
├── datasets/
│   ├── pdfs/                                     # source 10-K filings
│   ├── data/
│   │   ├── pages_db.json                         # 816 parsed pages + metadata
│   │   └── embed_db.npy                          # precomputed MiniLM embeddings
│   ├── financebench_open_source_distiled.jsonl   # FinanceBench records for the 10 questions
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

The parsed pages and embeddings ship with the repo, so you can skip the *Parse PDFs* cell and go straight to retrieval and evaluation. Only re-run it if you add filings to `datasets/pdfs/`.

---

## Roadmap

- [x] Evaluation with hit@k, recall@k and MRR
- [x] BM25, vector and hybrid compared head to head
- [x] Company and year filters applied before fusion
- [ ] Weighted RRF that gives vector search more weight
- [ ] Split pages into ~200-word chunks for the embeddings (MiniLM only reads the first ~256 tokens of a page)
- [ ] More questions and filings, to reduce the noise
- [ ] A vector + filters row
- [ ] Read the company and year from the question instead of using oracle filters
- [ ] Tune the RRF constant `k`
- [ ] Rerank the top results with a cross-encoder
- [ ] Generate answers from the top pages and compare them with FinanceBench's gold answers

---

## Credits

- [FinanceBench](https://github.com/patronus-ai/financebench) by Patronus AI, for the questions, answers and evidence pages (open-source sample, non-commercial licence)
- [PyMuPDF](https://pymupdf.readthedocs.io/) for PDF text extraction. Part of the parsing code comes from its docs.
- [rank-bm25](https://github.com/dorianbrown/rank_bm25), [sentence-transformers](https://www.sbert.net/) and [NLTK](https://www.nltk.org/)
