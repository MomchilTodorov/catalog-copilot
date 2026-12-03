# Catalog Copilot

A product-catalog recommender built as a stand-in for the IBM RAG and Agentic AI
capstone: messy listings in, a multimodal index and specialist agents out.

**Status:** milestones 0–3 of 10 done (extraction, retrieval + eval, multimodal
index, Gradio UI). Everything runs offline without an API key; the real path
uses a free-tier Gemini key.

Measured, not asserted: retrieval is scored against 20 labelled queries on every
change. See [`docs/results.md`](docs/results.md) for the experiment log.

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe scripts\make_placeholder_images.py

# no key needed
.\.venv\Scripts\python.exe -m catalog_copilot extract --offline
.\.venv\Scripts\python.exe -m catalog_copilot caption
.\.venv\Scripts\python.exe -m catalog_copilot index
.\.venv\Scripts\python.exe -m catalog_copilot search "noise cancelling headphones for flights" -k 3
.\.venv\Scripts\python.exe -m catalog_copilot eval
.\.venv\Scripts\python.exe -m catalog_copilot.app      # http://127.0.0.1:7860
.\.venv\Scripts\python.exe -m pytest
```

With a key:

```powershell
copy .env.example .env      # then paste GEMINI_API_KEY=... into .env
.\.venv\Scripts\python.exe -m catalog_copilot extract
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
| 4 | Retrieval quality: hybrid search, reranking, HNSW | 2 | next |
| 5 | Tool calling agent | 3 | |
| 6 | LangGraph orchestration + multi-agent | 3 | |
| 7 | Framework comparison (CrewAI) | 3 | |
| 8 | MCP server + client | 4 | |
| 9 | Integration, eval report, demo | 5 | |

## Results so far

Retrieval quality on 20 labelled queries (`catalog eval`):

| embedder | captions | Recall@5 | MRR |
|---|---|---|---|
| hashing 512d | none | 100% | 0.877 |
| hashing 512d | offline echo | 100% | 0.843 |
| Gemini 768d | none | 100% | **1.000** |
| Gemini 768d | Gemini vision | 100% | 0.975 |

Three findings worth more than the numbers:

1. The embedding model is the biggest single lever (+0.123 MRR, no other change).
2. A caption that restates the title *lowers* retrieval quality — noise dilutes
   the vector. Both caption variants regressed.
3. Recall@5 on a 16-document corpus measures nothing: k=5 is 31% of the index.
   The eval is saturated, so the next milestone starts by growing the corpus.

## Layout

```
catalog_copilot/
  schemas.py   domain model; the only thing other stages may trust
  config.py    env -> Settings, read once
  llm.py       Gemini / OpenRouter / mock behind one protocol
  extract.py   prompt, repair loop, offline heuristic
  embed.py     Gemini embeddings / deterministic hashing
  store.py     cosine search, metadata filters, JSON persistence
  evaluate.py  Recall@k, MRR, report
  vision.py    image captions (Gemini vision / offline echo)
  app.py       Gradio UI
  cli.py       python -m catalog_copilot <command>
data/raw/      messy supplier listings + placeholder images
data/eval/     20 labelled queries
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
