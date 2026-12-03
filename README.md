# Catalog Copilot

A product-catalog recommender built as a stand-in for the IBM RAG and Agentic AI
capstone: messy listings in, a multimodal index and specialist agents out.

**Status:** milestones 0–4 of 10 done (extraction, retrieval + eval, multimodal
index, Gradio UI, hybrid search experiment). Everything runs offline without an
API key; the real path uses a free-tier Gemini key.

Measured, not asserted: retrieval is scored against 58 labelled queries on
every change. See [`docs/results.md`](docs/results.md) for the experiment log.

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe scripts\make_placeholder_images.py

# no key needed
.\.venv\Scripts\python.exe -m catalog_copilot extract --offline
.\.venv\Scripts\python.exe -m catalog_copilot index --products data/reference/products.json
.\.venv\Scripts\python.exe -m catalog_copilot search "noise cancelling headphones for flights" -k 3
.\.venv\Scripts\python.exe -m catalog_copilot eval --mode dense --products data/reference/products.json
.\.venv\Scripts\python.exe -m catalog_copilot.app      # http://127.0.0.1:7860
.\.venv\Scripts\python.exe -m pytest
```

The catalogue and the labelled queries are committed, so you never have to
regenerate them to run the app. To change the data:

```powershell
.\.venv\Scripts\python.exe scripts\expand_catalog.py   # 103 listings + reference products
.\.venv\Scripts\python.exe scripts\expand_queries.py   # 58 labelled queries
```

With a key:

```powershell
copy .env.example .env      # then paste GEMINI_API_KEY=... into .env
.\.venv\Scripts\python.exe -m catalog_copilot extract
.\.venv\Scripts\python.exe -m catalog_copilot eval     # dense + BM25 + hybrid
```

## Milestones

Full mapping to all 30 official modules and the verification rubric:
[`docs/curriculum-map.md`](docs/curriculum-map.md).

| # | Milestone | Capstone module | State |
|---|-----------|-----------------|-------|
| 0 | Repo, config, test harness | - | done |
| 1 | Structured extraction: raw text -> validated `Product` | 1 | done |
| 1b | LangChain port + prompt experiment | 1 | credited (course 1 done) |
| 2 | Embeddings, vector store, retrieval baseline + eval | 2 | done |
| 3 | Multimodal index + Gradio UI | 2 | done |
| 4 | Retrieval quality: 103-product corpus, BM25, hybrid fusion | 2 | done |
| 5 | Tool calling agent | 3 | |
| 6 | LangGraph orchestration + multi-agent | 3 | |
| 7 | Framework comparison (CrewAI) | 3 | |
| 8 | MCP server + client | 4 | |
| 9 | Integration, eval report, demo | 5 | |

## Results so far

Experiment 1 (16 products) is in `docs/results.md`; it saturated at MRR 1.000
and forced the corpus to grow. Experiment 2 is the current baseline:

| retriever | Recall@5 | MRR |
|---|---|---|
| dense (Gemini 768d) | **92.4%** | **0.867** |
| BM25 | 79.2% | 0.759 |
| hybrid (RRF) | 87.5% | 0.829 |

Three findings worth more than the numbers:

1. The embedding model is the biggest single lever: swapping hashing for Gemini
   moved MRR 0.877 -> 1.000 on the small corpus with no other change.
2. A caption that restates the title *lowers* retrieval quality — noise dilutes
   the vector. Both caption variants regressed.
3. **Hybrid search lost at every weight and depth.** RRF cannot tell that BM25
   is eight points weaker, so it promotes documents only BM25 likes. Dense stays
   the default; the fusion code stays because it will matter once the catalogue
   has part numbers.

## Layout

```
catalog_copilot/
  schemas.py   domain model; the only thing other stages may trust
  config.py    env -> Settings, read once
  llm.py       Gemini / OpenRouter / mock behind one protocol
  extract.py   prompt, repair loop, offline heuristic
  embed.py     Gemini embeddings / deterministic hashing
  bm25.py      lexical retrieval over the same tokenizer
  retrieve.py  dense / BM25 / hybrid (reciprocal rank fusion)
  store.py     cosine search, metadata filters, JSON persistence
  evaluate.py  Recall@k, MRR, side-by-side comparison
  vision.py    image captions (Gemini vision / offline echo)
  app.py       Gradio UI
  cli.py       python -m catalog_copilot <command>
data/raw/      messy supplier listings (seed + generated) + placeholder images
data/reference/ 103 ground-truth products used to label the eval
data/eval/     58 labelled queries
scripts/       catalogue generation, query derivation, hybrid tuning
tests/         schema, provider, extraction, retrieval, eval, vision
```

## Design notes

- **The model proposes, pydantic decides.** `Product` uses `extra="forbid"`, so
  an invented field fails loudly instead of flowing downstream.
- **Repair beats retry.** A validation error is sent back to the model with the
  original listing; one extra round fixes most bad enum values.
- **No vendor SDKs.** Both providers are plain HTTP, so swapping them is config.
- **Gemini needs a flattened schema.** `to_gemini_schema` inlines `$ref`s and
  drops keywords the API rejects (`pattern`, `title`, `additionalProperties`).
- **The heuristic extractor is a stub.** It exists so tests and demos run with
  no key. Do not grow it; improve the prompt and the repair loop instead.
