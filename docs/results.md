# Retrieval results log

Every number here is produced by `catalog eval` against the labelled queries in
`data/eval/queries.json`. Reports are written to `data/processed/eval_*.json`.
Experiment 1 uses the original 20 queries; experiment 2 uses all 58.

For the capstone summary across extraction, retrieval, agents and MCP, see
[`eval-report.md`](eval-report.md).

## Experiment 1: embedding model and image captions

| setup | embedder | captions | Recall@5 | MRR |
|-------|----------|----------|----------|-----|
| A | hashing (512d) | none | 100% | 0.877 |
| B | hashing (512d) | offline echo | 100% | 0.843 |
| C | Gemini (768d) | none | 100% | **1.000** |
| D | Gemini (768d) | Gemini vision | 100% | 0.975 |

### What it shows

1. **The embedding model is the single biggest lever.** Swapping hashing for
   Gemini moved MRR 0.877 -> 1.000 (+0.123) with no other change. Every synonym
   failure ("lightweight laptop" -> MacBook, "portable computer" -> MacBook)
   disappeared.
2. **Captions that add no information make retrieval worse.** Both caption
   variants cost MRR. With Gemini embeddings the drop is 1.000 -> 0.975; with
   hashing it is 0.877 -> 0.843. A caption that restates the product name is
   noise, and noise dilutes the vector.
3. **The multimodal stage is data-blocked, not code-blocked.** The "images" are
   generated cards containing the product name as text, so Gemini correctly
   described them as *"an image featuring text that reads 'Sony WH-1000XM5'"*.
   There is no colour, material, or form factor to extract. Real photos would
   give the caption something to add.

### Caveats

- **Corpus is 16 documents, k=5.** Recall@5 retrieves 31% of the catalogue, so
  100% recall is guaranteed and meaningless. MRR is the only informative metric,
  and at 1.000 it is now saturated too. The next milestone must grow the corpus
  before any further retrieval work can be measured.
- One query was not rank-1 in setup C: "full-frame camera for video and photos"
  returned the Fujifilm before the Canon. Both are full-frame-capable hybrids;
  the label is arguably ambiguous.

## Experiment 2: a corpus where the numbers can move

Experiment 1 ended saturated: 16 documents, k=5, MRR 1.000. Step one was making
the test harder, not adding retrieval tricks.

- **103 products** (16 curated + 87 generated), 10–12 per category, with
  deliberate near-duplicates (five strong-ANC over-ear headphones, four 27-inch
  4K USB-C monitors).
- **58 labelled queries**: the original 20, plus 38 derived by filtering the
  catalogue's traits (`scripts/expand_queries.py`). Gold answers are computed
  from the same data the retriever reads, so a label cannot drift from the
  corpus. Median gold-set size is 2.
- k=5 now retrieves **5%** of the corpus, so Recall@5 can actually fall.

### The three retrievers

| retriever | Recall@5 | MRR | queries won |
|-----------|----------|-----|-------------|
| dense (Gemini 768d) | **92.4%** | **0.867** | 50/58 |
| BM25 | 79.2% | 0.759 | 6/58 |
| hybrid (RRF 1:1) | 87.5% | 0.829 | 2/58 |

### The finding: hybrid lost

Fusing dense with BM25 **made retrieval worse at every weight and depth tried**:

| depth | BM25 weight | Recall@5 | MRR |
|-------|-------------|----------|-----|
| 10 | 0.3 | 91.9% | 0.842 |
| 10 | 1.0 | 91.4% | **0.858** |
| 20 | 0.3 | 91.0% | 0.826 |
| 50 | 1.0 | 87.5% | 0.829 |

The best fusion (0.858) is still below dense alone (0.867). This is worth
stating plainly because "hybrid search is better" is repeated everywhere:

- Reciprocal rank fusion has no idea that one list is better than the other.
  With equal weights it promotes documents BM25 likes and dense does not.
  "portable computer under 1200" goes from rank 1 to not-in-top-5 because
  portable speakers match "portable".
- BM25 wins exactly where you would expect: rare exact tokens. It beat dense on
  6 queries -- "27-inch 5K display", "GPS running watch for triathlon", "long
  battery" -- and lost on 52.
- Weighting BM25 down helps a little, but never past dense.

**Decision: dense stays the default.** `BM25Retriever` and `HybridRetriever`
stay in the codebase, selectable with `eval --mode`, because the fusion
machinery is needed the moment the catalog has SKUs, model numbers or part
codes that embeddings smear. On this catalogue, it does not pay for itself.

### The gated variant, measured

`gate=True` lets BM25 *reorder* dense's candidates but not introduce its own.
The motivation was concrete — "27-inch 5K display" should not surface a 4K
monitor just because "monitor" is a lexical match.

| gate | depth | BM25 weight | Recall@5 | MRR |
|------|-------|-------------|----------|-----|
| off | 20 | 1.0 | 90.1% | 0.842 |
| **on** | **20** | **1.0** | **90.1%** | **0.851** |
| on | 50 | 1.0 | 87.5% | 0.829 |
| — | — | dense only | **92.4%** | **0.867** |

Gating recovers about a third of the loss (+0.009 at the best setting) and still
does not beat dense. That is a clean answer: on this catalogue, BM25's evidence
is not *complementary* enough to be worth fusing. It is not that the fusion is
badly implemented — it is that Gemini embeddings already rank the 5K monitor
above the 4K one often enough that the rare-token wins do not repay the
lexical noise.

`gate=False` remains the default for `--mode hybrid`, because the gated variant
has no use case the dense retriever does not already cover.

### The cost of measurement

Every eval re-embedded the corpus, and each item counts against the free tier
even inside a batch. That is how 1000 items disappeared in one afternoon. The
fix is `EmbeddingCache`: vectors are keyed by (model, task, text) and stored in
`data/cache/embeddings.json`, so re-running an experiment is free. The same
afternoon also produced adaptive batch splitting — on a 429 a batch halves
instead of failing.

### Extraction quality vs retrieval quality

Same catalogue, two processed files:

| index built from | Recall@5 | MRR |
|------------------|----------|-----|
| reference (oracle extraction) | 92.4% | 0.867 |
| Gemini extraction of the raw listings | 92.6% | 0.866 |

They are within noise of each other, which is the useful part: the pipeline's
retrieval is not limited by extraction. It is limited by the query/label gap.

The first extraction run filled only `summary` and scored 0.873. The current one
also fills `features`, `attributes`, `audience` and `use_cases` -- the fields the
agent's comparison tool needs -- and scores 0.866. That is noise, not a
regression: richer structured records did not cost retrieval quality.

### Caveats

- **Partial labels.** Gold sets are capped at five ids so Recall@5 can reach
  1.0. For broad queries the gold set is the *labelled* subset, not every
  relevant product.
- **One tuned scalar.** The fusion weight was picked on this query set. It is a
  five-point grid, not a sweep, but it is still a choice made with the test in
  view -- which is exactly why the conclusion is "do not use it", not "we found
  the best weight".
- **Generated half is synthetic.** Names and specs are plausible, not
  authoritative. The curated sixteen keep their real listings.

## PostgreSQL vector search comparison

The comparison uses the same 103 reference products, 58 labelled queries,
category and price filters, and precomputed vectors for both backends. Both
use exact cosine search. The PostgreSQL run used a temporary PGlite 0.6.3
database with pgvector 0.8.7 on the same Windows machine as the Python run.

| Embeddings | Backend | Recall@5 | MRR | Median search |
|---|---|---:|---:|---:|
| Offline hashing (512d) | Python | 76.9% | 0.744 | 5.31 ms |
| Offline hashing (512d) | PostgreSQL | 76.9% | 0.741 | 3.04 ms |
| Cached Gemini (768d) | Python | 92.4% | 0.867 | 8.03 ms |
| Cached Gemini (768d) | PostgreSQL | 92.4% | 0.867 | 6.28 ms |

With Gemini, both backends returned the same products in the same order for all
58 queries. With hashing, 52 of 58 top-five rankings matched exactly. These
results check that moving retrieval to a database preserves measured quality
on this sample. The latency includes opening a loopback connection per
PostgreSQL query and excludes embedding generation. Treat it as a local timing
for this dataset and runtime. A deployment with a native server, a different
network, or a larger catalog needs its own measurements.

Use the [PostgreSQL setup](../README.md#postgresql-vector-search) to reproduce
the comparison. Set `CATALOG_OFFLINE=1` for hashing. Use your configured Gemini
key with offline mode disabled for the Gemini run.

## How to reproduce

```powershell
python scripts/expand_catalog.py                   # 103 listings + reference
python scripts/make_placeholder_images.py
python scripts/expand_queries.py                   # 58 labelled queries
python -m catalog_copilot extract                  # Gemini, ~8 min on free tier
python -m catalog_copilot eval                     # dense + BM25 + hybrid
python -m catalog_copilot eval --mode dense --products data/reference/products.json
```
