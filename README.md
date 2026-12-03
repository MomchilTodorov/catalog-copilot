# Catalog Copilot

A product-catalog recommender built as a stand-in for the IBM RAG and Agentic AI
capstone: messy listings in, a multimodal index and specialist agents out.

**Status:** milestone 1 of 10 (structured extraction). Everything runs offline
without an API key; the real path uses a free-tier Gemini key.

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe scripts\make_placeholder_images.py

# no key needed
.\.venv\Scripts\python.exe -m catalog_copilot extract --offline
.\.venv\Scripts\python.exe -m pytest
```

With a key:

```powershell
copy .env.example .env      # then paste GEMINI_API_KEY=... into .env
.\.venv\Scripts\python.exe -m catalog_copilot extract
```

## Milestones

| # | Milestone | Capstone module | State |
|---|-----------|-----------------|-------|
| 0 | Repo, config, test harness | - | done |
| 1 | Structured extraction: raw text -> validated `Product` | 1 | done |
| 2 | Embeddings + vector store + retrieval eval | 2 | next |
| 3 | Multimodal: image descriptions in the index, Gradio UI | 2 | |
| 4 | Retrieval quality: hybrid search, reranking, filtering | 2 | |
| 5 | Tool-calling agent, then a LangGraph state machine | 3 | |
| 6 | Multi-agent: planner + retriever + critic | 3 | |
| 7 | Framework comparison (CrewAI) on the same workflow | 3 | |
| 8 | MCP server exposing search/recommend/compare tools | 4 | |
| 9 | Capstone integration, eval report, demo | 5 | |

## Layout

```
catalog_copilot/
  schemas.py   domain model; the only thing other stages may trust
  config.py    env -> Settings, read once
  llm.py       Gemini / OpenRouter / mock behind one protocol
  extract.py   prompt, repair loop, offline heuristic
  cli.py       python -m catalog_copilot extract ...
data/raw/      messy supplier listings + placeholder images
tests/         schema, provider, extraction tests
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
