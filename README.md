# Catalog Copilot

A product-catalog recommender built as a stand-in for the IBM RAG and Agentic AI
capstone: messy listings in, a multimodal index and specialist agents out.

```
listings -> extract -> Product -> embed -> index -> retrieve -> tools
                                                        |         |
                                                        |         +--> MCP server
                                                        |                |
                                                        +--> agent --> graph --> crew
                                                                 |
                                                              Gradio app / CLI
```

**Status:** all ten milestones done, plus the optional backlog: token accounting,
a harder task set, a real MCP host, a human-evaluation protocol and a deployable
app. Everything runs offline without an API key; the real path uses a free-tier
Gemini key. **130 tests pass** and `catalog verify` runs 10 end-to-end checks
keylessly.

**Live demo:** <https://catalog-copilot.onrender.com> (free Render instance; it
sleeps after ~15 minutes idle, so the first request can take a minute to wake).
Deployment notes are in [`docs/deploy.md`](docs/deploy.md).

**Public limits:** 10 agent questions and 60 searches per hour per visitor, plus
shared caps of 60/300 per hour and 150/1,000 per day. They are in-memory sliding
windows, so a redeploy resets them. Tune with `CATALOG_ASK_*` and
`CATALOG_SEARCH_*` (see [`.env.example`](.env.example)); set
`CATALOG_APP_AUTH=user:password` for a genuinely private link.

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/MomchilTodorov/catalog-copilot)

Measured, not asserted: retrieval is scored against 58 labelled queries on every
change, and three agent engines run the same ten declared tasks. The consolidated
report is [`docs/eval-report.md`](docs/eval-report.md); the experiment log is
[`docs/results.md`](docs/results.md).

## PostgreSQL vector search

Start the local PostgreSQL service, install the optional driver and index the
reference catalog. Offline mode uses deterministic hashing vectors and works
without a model key.

```powershell
docker compose -f compose.pgvector.yml up -d --wait
.\.venv\Scripts\python.exe -m pip install -e ".[pgvector]"
$env:CATALOG_PGVECTOR_DSN = 'postgresql://catalog:catalog-local@127.0.0.1:5433/catalog'
$env:CATALOG_OFFLINE = '1'
.\.venv\Scripts\python.exe -m catalog_copilot index --backend pgvector --products data/reference/products.json
.\.venv\Scripts\python.exe -m catalog_copilot search "headphones for commuting" --backend pgvector --category headphones --max-price 400
.\.venv\Scripts\python.exe -m catalog_copilot.app --backend pgvector --products data/reference/products.json
```

The Compose service binds to localhost and uses a development password.
For an existing PostgreSQL database with pgvector available, apply
[`sql/pgvector.sql`](sql/pgvector.sql) and set the DSN in your environment.
The app indexes its selected catalog on startup. CLI indexing and search must
use the same embedding configuration. Hashing and Gemini use separate indexes.
The default backend for the CLI and app is `memory`.

Compare both backends with the same embeddings and query filters. See
the [PostgreSQL comparison](docs/results.md#postgresql-vector-search-comparison)
for the measured results and conditions.

```powershell
.\.venv\Scripts\python.exe -m catalog_copilot eval --mode compare-pgvector --products data/reference/products.json --output data/processed/pgvector-benchmark.json
```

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
.\.venv\Scripts\python.exe -m catalog_copilot verify    # end-to-end, no model
.\.venv\Scripts\python.exe -m catalog_copilot.app      # http://127.0.0.1:7860
.\.venv\Scripts\python.exe -m catalog_copilot.app --share   # temporary public URL
.\.venv\Scripts\python.exe -m uvicorn catalog_copilot.server:app --port 8000   # JSON API + demo
.\.venv\Scripts\python.exe -m catalog_copilot.mcp_client --list   # tools over stdio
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
.\.venv\Scripts\python.exe -m catalog_copilot ask "noise cancelling headphones for flights under 400" --trace
.\.venv\Scripts\python.exe -m catalog_copilot ask "compare the Sony WH-1000XM5 with the Bose QuietComfort SE" --engine graph --trace
.\.venv\Scripts\python.exe scripts\eval_agent.py      # 10 declared agent tasks
.\.venv\Scripts\python.exe scripts\eval_agent.py --tasks data/eval/agent_tasks_hard.json --engine graph
.\.venv\Scripts\python.exe scripts\compare_engines.py # agent vs graph, same tasks
.\.venv\Scripts\python.exe scripts\compare_engines.py --tasks data/eval/agent_tasks_hard.json
.\.venv\Scripts\python.exe scripts\human_eval.py sheet   # blind ratings; then fill the CSV
.\.venv\Scripts\python.exe scripts\human_eval.py score
.\.venv\Scripts\python.exe -m catalog_copilot ask "what categories do you have?" --mcp --trace
.\.venv\Scripts\python.exe -m pip install -e ".[frameworks]"  # only for M7
.\.venv\Scripts\python.exe scripts\compare_frameworks.py      # CrewAI on the same tasks
```

## JSON API and n8n

The Gradio demo and the MCP server are two views of the same four tools. The
third is a plain JSON API, for clients that should not have to speak MCP to ask
a question:

| Endpoint | Returns |
|---|---|
| `GET /api/search?query=…&k=5&category=…&max_price=…` | ranked hits, same fields the agent sees |
| `GET /api/products/{id}` | full record, or 404 with a hint |
| `POST /api/compare` `{"product_ids": […]}` | attributes aligned across products |
| `GET /api/categories` | counts and price ranges |
| `GET /healthz` | ready state, product count, backend |

Every failure is `{"error": …}` with a status code, validation failures included.
Set `CATALOG_API_TOKEN` to require a bearer token; leave it unset and the API is
open. The demo stays mounted at `/`, so existing links keep working, and the
interactive contract is at `/docs`.

A community node consumes it:
[`n8n-nodes-catalog-copilot`](https://github.com/MomchilTodorov/n8n-nodes-catalog-copilot)
— search, product lookup, comparison and categories as n8n operations, with
results split into items. That package also carries the pattern this repo argues
for: unit tests for the contract, plus a `npm run check` that exercises the live
server, because unit tests can pass while the seam between two processes is
broken.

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
| 5 | Tool calling agent: search, detail, compare, category tools | 3 | done |
| 6 | LangGraph orchestration: router, specialists, reflection | 3 | done |
| 7 | Framework comparison (CrewAI) | 3 | done |
| 8 | MCP server + client | 4 | done |
| 9 | Integration, eval report, demo | 5 | done |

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

The extraction-built index (not committed) scores 92.6% / 0.866, including the
`features` and `attributes` the agent's comparison tool uses. Richer records did
not cost retrieval quality.

Milestone 5 is documented separately: [`docs/milestone-5-agent.md`](docs/milestone-5-agent.md).
The agent scores **10/10** on a declared task set, at a median of **1,863 tokens**
per question; the tasks and their caveats are in that document.

Milestone 6 adds a router and specialists: [`docs/milestone-6-graph.md`](docs/milestone-6-graph.md).
Both engines pass **10/10** on the easy set; the graph routes **10/10** correctly,
fixes the one grounding violation the single agent produced, and used a median of
**1,369 tokens**. On the harder multi-constraint set both pass **10/10** in a
clean rerun, but an earlier run had the agent hit the step limit twice -- one run
cannot rank them. The graph's consistent miss is routing a two-category budget
question to `general`.

Milestone 7 is the framework comparison: [`docs/milestone-7-frameworks.md`](docs/milestone-7-frameworks.md).
A CrewAI researcher/writer crew passes **10/10** and grounds **10/10**, but uses
a median of four tool calls, eight model requests and ~9k tokens per question,
and loses a useful alternative in the hand-off. The graph stays the default.

Milestone 8 puts the same four tools behind MCP: [`docs/milestone-8-mcp.md`](docs/milestone-8-mcp.md).
The server speaks stdio and Streamable HTTP, a permission gate filters discovery
and fails closed on direct calls, and both transports are tested end to end.
`mcp_host.py` then lets the real agent discover and call those tools with
`catalog ask --mcp`, so the boundary has a host, not just a client script.

Milestone 9 ties the stages together: `catalog verify` runs **10/10** offline
checks (data, extraction, index, retrieval, tools, agent loop, MCP subprocess and
Gradio app) in ~2.5 s. The final suite is **130 tests**. The consolidated report
is [`docs/eval-report.md`](docs/eval-report.md); the demo script is
[`docs/demo.md`](docs/demo.md); deployment is [`docs/deploy.md`](docs/deploy.md).

## Optional work

The report's "what next" list was attempted rather than left as a wish:

| item | result |
|---|---|
| Token accounting for M5/M6 | `usageMetadata` summed per turn; medians 1,863 / 1,369 tokens |
| Harder task set | 10 multi-constraint tasks; both 10/10 on rerun, agent hit step limit twice on first run |
| Real MCP host | `MCPToolbox` + `catalog ask --mcp` / `--mcp-url` |
| Human evaluation | blind sheet, key and scoring script; **no ratings yet** |
| Real product photography | blocked: image-generation credentials rejected; licensing unresolved |
| Deployment | Render demo live and verified end to end; HF Gradio Spaces now require PRO; Dockerfile untested |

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
  index.py     Product list -> VectorStore (shared by CLI and app)
  evaluate.py  Recall@k, MRR, side-by-side comparison
  tools.py     the agent's tool surface: schemas, handlers, error values
  agent.py     hand-written tool-calling loop + Gemini function calling
  agent_eval.py  score a run: required tools, cited products, step limit
  human_eval.py  blind A/B/C rating sheet and summary for the three engines
  graph.py     LangGraph router, four specialists, deterministic reflection
  crew.py      CrewAI researcher/writer port, used by the M7 comparison
  mcp_server.py  the four tools over stdio or Streamable HTTP, with an allow-list
  mcp_client.py  discover or call those tools from a separate process
  mcp_host.py  MCPToolbox: the agent loop's tools, discovered over MCP
  verify.py    offline end-to-end checks behind `catalog verify`
  vision.py    image captions (Gemini vision / offline echo)
  app.py       Gradio UI: Search and Agent tabs
  cli.py       python -m catalog_copilot <command>
app.py         root entrypoint for Spaces / Render
Dockerfile     container image for the same app
data/raw/      messy supplier listings (seed + generated) + placeholder images
data/reference/ 103 ground-truth products used to label the eval
data/eval/     58 labelled queries + easy and hard agent task sets
scripts/       catalogue generation, query derivation, hybrid tuning
tests/         extraction, retrieval, agents, MCP, integration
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
- **Tools return data, not prose.** The agent composes the answer; a tool that
  returns a sentence hides its evidence. Errors come back as values so the model
  can correct itself instead of crashing the loop.
- **The agent loop is hand-written first.** LangGraph arrives in milestone 6;
  owning the eighty-line loop now makes the framework's state machine legible.
- **Gemini 3 needs its `thoughtSignature` echoed.** Each function call carries
  an opaque signature that must be sent back on the same part, or the next turn
  is a 400.
- **Provider schemas are smaller than pydantic.** Gemini cannot express
  `dict[str, str]`; extraction uses a list of `{name, value}` pairs at the wire
  boundary and folds it back into a dict at the domain boundary.
- **A graph buys narrower routes, not smarter prose.** The router is one cheap
  JSON call; each specialist sees only the tools it needs. The measured win was
  grounding by one answer, and the doc says so.
- **Reflection is deterministic where it can be.** Empty answers, missing
  citations and invented prices are checked in code, not by a second model.
  Budget numbers from the shopper's question are explicitly allowed.
- **MCP is a boundary, not a second implementation.** The server delegates to
  `CatalogTools`; the client speaks the protocol. Domain errors stay in-band
  (`{"error": ...}`), permission denials are protocol errors. The allow-list
  scopes capability and is not authentication.
- **A passing unit test is not a working seam.** Each stage had green tests before
  the first live run found a real failure, and `catalog verify` exists because the
  interesting bugs live between stages. It is also the only check that needs no
  key, so it is the first thing to run.
- **The evaluation is a regression suite, not a benchmark.** The ten tasks are at
  ceiling, the author wrote the labels, and one run per task cannot separate the
  engines on correctness. The report says that instead of ranking them anyway.
