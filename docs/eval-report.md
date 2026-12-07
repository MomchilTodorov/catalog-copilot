# Capstone evaluation report

This is the consolidated report for Catalog Copilot, the capstone equivalent of
the IBM RAG and Agentic AI certificate. It does not replace the per-milestone
documents; it puts their numbers in one place, states what the measurements can
support, and lists the failures that shaped the system.

The short version:

- **122 tests pass** and `catalog verify` runs **10/10** end-to-end checks in
  about 2.5 s with no API key, no network and no model.
- Dense retrieval scores **92.4% Recall@5 / 0.867 MRR** on 58 labelled queries.
  BM25 and hybrid fusion lost at every measured setting.
- The single agent and the LangGraph graph both pass **10/10** declared tasks;
  the graph grounds **10/10** answers against the agent's **9/10**. On a harder
  set both pass **10/10** in a clean rerun, but an earlier run had the agent hit
  the step limit twice -- one run is not enough to rank them.
- Token accounting is measured for all three engines: median **1,863** (agent),
  **1,369** (graph) and **9,006** (CrewAI) tokens per question.
- The CrewAI crew also passes **10/10** and grounds **10/10**, at roughly four
  times the tool calls and eight model requests per question.
- The four tools are exposed over MCP on stdio and Streamable HTTP, with a
  permission gate that filters discovery and fails closed on direct calls. A
  real agent host now discovers and calls them through `MCPToolbox`.

## What was built

```
listings -> extract -> Product -> embed -> index -> retrieve -> tools
                                                        |         |
                                                        |         +--> MCP server
                                                        |                |
                                                        +--> agent --> graph --> crew
                                                                 |
                                                              Gradio app / CLI
```

| stage | module | evidence |
|---|---|---|
| extraction | `extract.py`, `schemas.py` | 103/103 committed products validate; 103/103 raw listings pass the offline extractor |
| retrieval | `embed.py`, `store.py`, `retrieve.py`, `evaluate.py` | 58 labelled queries, three retrievers, logged in `results.md` |
| tool surface | `tools.py` | tool tests plus four calls in the integration check |
| agent | `agent.py` | 10 declared tasks, scripted offline loop in the integration check |
| graph | `graph.py` | same 10 tasks, route and grounding comparison |
| crew | `crew.py` | same 10 tasks, framework comparison |
| MCP | `mcp_server.py`, `mcp_client.py`, `mcp_host.py` | 9 protocol/host tests over real subprocesses |
| app / CLI | `app.py`, `cli.py` | app builds offline; `verify` exercises every stage |

## 1. Extraction

The committed pipeline produced **103 products from 103 raw listings**, all
validated by `Product` (`extra="forbid"`, enum categories, bounded prices and
summaries). The offline heuristic extracts and validates the same 103 listings,
which is why the tests and demo run without a key.

Two limits matter:

- **Validity is not accuracy.** Schema validation proves the shape, not that a
  feature is true. There is no independent fact-check of the generated half.
- **The offline extractor is a stub.** It exists to keep the loop runnable, not
  to compete with the model. Its 103/103 result is a wiring check.

The extraction-built index scores 92.6% / 0.866 against the oracle index's
92.4% / 0.867, so retrieval is not limited by extraction on this corpus.

## 2. Retrieval

58 labelled queries, k=5, 103 products. Gold sets are capped at five source ids
so Recall@5 can reach 1.0.

| retriever | Recall@5 | MRR | queries won |
|---|---|---|---|
| dense (Gemini 768d) | **92.4%** | **0.867** | 50/58 |
| BM25 | 79.2% | 0.759 | 6/58 |
| hybrid (RRF 1:1) | 87.5% | 0.829 | 2/58 |

The finding is the negative one: **hybrid fusion lost at every weight and depth
tried**, including the gated variant (best 0.851 MRR). RRF cannot tell that one
list is stronger, so it promotes lexical matches dense would not. Dense stays the
default; the fusion code stays for a future catalogue with part numbers.

Why this is credible: the corpus was grown from 16 to 103 products specifically
because the first experiment saturated at MRR 1.000. The new corpus has
near-duplicates (five strong-ANC headphones, four 27-inch 4K monitors) and k=5
retrieves only 5% of it. The numbers can move, and they did.

## 3. Agents

Same ten tasks, same catalogue, same `gemini-3.5-flash-lite`, one run each.

| engine | pass | grounded | routes | repairs | median tool calls | median tokens | median time | lines |
|---|---|---|---|---|---|---|---|---|
| single agent (M5) | 10/10 | 9/10 | -- | 0 | 1 | 1,863 | 2.0 s | 307 |
| graph (M6) | 10/10 | 10/10 | 10/10 | 1 | 1 | 1,369 | 2.6 s | 319 |
| CrewAI (M7) | 10/10 | 10/10 | -- | -- | 4 | 9,006 | 5.5 s | 234 |

Three readings, in order of confidence:

1. **Task completion is at ceiling.** All three engines pass everything, so the
   task set cannot rank them on correctness. It is a regression suite, not a
   benchmark.
2. **The graph's one-answer grounding win is specific, not general.** The single
   agent wrote that the Sony was "$100 cheaper" when the difference is $100.99;
   the graph's compare specialist did not. The graph's own reflection would have
   flagged that derivation.
3. **The crew's cost is real.** Median 4 tool calls against 1, eight model
   requests and ~9,006 tokens per question, and a 5.5 s median. The extreme task
   (`coffee-grinder-under-500`) used 8 calls, 20 requests and 34,404 tokens,
   alternating search and category listing. With no router, nothing told the
   researcher it already had enough evidence.

The graph stays the default. CrewAI is a credible way to prototype a fixed
researcher/writer split; it gives up routing, tool restriction and deterministic
reflection, which are the controls that caught the failures below.

### The harder task set

The original ten tasks saturated, so a second file
(`data/eval/agent_tasks_hard.json`) adds ten multi-constraint questions: three
constraints at once, a shortlist of three, a two-category budget, an exclusion,
and comparisons that require every named product. The scorer gained
`expect_all`, `min_hits` and `expect_groups` for these.

| engine | pass | grounded | routes correct | repairs | median tokens |
|---|---|---|---|---|---|
| single agent (M5) | 10/10 | 10/10 | -- | 0 | 3,486 |
| graph (M6) | 10/10 | 10/10 | 9/10 | 0 | 3,290 |

The clean rerun does **not** separate the engines on pass rate, and that is the
result worth keeping. An earlier run of the same task file had the single agent
hit the six-step limit on `triple-constraint-headphones` and
`non-apple-laptop-16gb`: it kept searching instead of narrowing, and never wrote
an answer. The rerun passed both. Model sampling, not a code change, moved the
score by two tasks. With one run per task, the hard set is a variance probe, not
a ranking.

One finding is stable across both runs: the graph routed
`monitor-keyboard-combo-600` to `general` instead of `lookup`. Its general route
still produced a valid monitor-and-keyboard pair, so the answer passed while the
route did not. The task combines two categories and a budget; the router reads it
as an open-ended request.

The hard set also exposed a false positive in the grounding checker: a correct
pair total (`$349 + $129 = $478`) was flagged as invented. The checker now
accepts exact pairwise sums and differences of evidence prices, which covers the
common "these two together cost" case without blessing arbitrary arithmetic.
Rounded derivations such as "$100 cheaper" are still flagged, because they are the
failure mode the check exists for.

The hard set is small and authored by the same person. Its value is that it
produces failures and variance the easy set hides, not that it crowns an engine.

## 4. Error analysis

Several failures are worth more than the pass rates.

### The crew lost a useful near-miss

`coffee-grinder-under-500` asks for a grinder under $500. The researcher found
the Philips 3200 LatteGo at $549 -- over budget, but relevant -- and the writer
reduced the run to "nothing matched". The grinder-plus-maker alternative that
M5 and M6 offered never reached the findings. The answer is technically true and
less useful.

**Cause:** a lossy summary between two agents. **Fix if this were a product:**
pass structured evidence, not prose, across the hand-off; or keep one agent and
let reflection check for discarded candidates.

### The metric missed a wrong answer

The first CrewAI run scored 10/10 and grounded 10/10, but
`vague-request-categories` answered "No suitable products were found" instead of
listing categories. The task has an empty `expect_any`, so any non-empty answer
passes.

**Cause:** the scorer checks tools and citations, not text. An `expect_text_any`
check would have caught it, but the task file was left unchanged so the three
engines stay comparable. The bug was found by reading the answer, not by the
metric. That is the honest limit of this evaluation.

### Reflection rejected a derived price

The single agent's compare answer said "$100 cheaper"; the real difference is
$100.99. The graph's reflection treats dollar amounts absent from tool results as
invented and permits only amounts stated in the shopper's question. A rounded
derivation is exactly where arithmetic errors hide, so it is flagged rather than
excused.

**Cause:** the checker is strict by design. **Cost:** a legitimate paraphrase can
trigger a repair. One repair pass, then the answer is reported with the remaining
problem, so the failure is visible instead of silent.

The hard set exposed the opposite error: a correct pair total (`$349 + $129 =
$478`) was flagged as invented. The checker now accepts exact pairwise sums and
differences of evidence prices, which covers the common "these two together cost"
case without blessing arbitrary arithmetic. Rounded derivations such as
"$100 cheaper" are still flagged, because they are the failure mode the check
exists for.

### Hybrid retrieval promoted a lexical trap

"portable computer under 1200" ranked the MacBook first with dense retrieval and
fell out of the top five with equal-weight RRF, because portable speakers match
"portable". BM25's rare-token wins (6 queries) did not repay its 52 losses.

**Cause:** fusion without a quality prior. **Decision:** dense default, fusion
kept but not used.

## 5. MCP boundary

The four catalogue tools are served over stdio and Streamable HTTP. The tool
implementations are unchanged; the server is a transport and permission boundary.

Verified:

- discovery returns the four tools with descriptions and generated schemas;
- delegation preserves the tool data contract, including `{"error": ...}` for an
  unknown id;
- `--allow` filters discovery and denies a direct call to a hidden tool;
- both transports complete a real client/server round trip in subprocesses;
- the client merges JSON arguments and `--arg key=value` shorthand;
- `MCPToolbox` discovers the server's tools and the M5/M6 loop calls them across
  the process boundary (`catalog ask --mcp`), so the host is not just a script.

Not covered: resources, prompts, sampling, roots, elicitation, authentication,
TLS, rate limiting, pooling. The gate scopes capability; it does not authenticate.

## 6. Integration

`catalog verify` is the capstone's end-to-end check. It runs with no key:

| check | result |
|---|---|
| data.products | 103 products, 10 categories, unique ids |
| data.queries | 58 queries, all gold source ids exist |
| data.tasks | 20 agent tasks across 2 files; tools and ids valid |
| extract.offline | 103/103 listings -> a valid Product |
| index.offline | 103 records, dim 512 |
| retrieval.dense | 4/4 probes in top 5; price filter holds |
| tools.surface | 4/4 tools; unknown id returns an error value |
| agent.scripted | search -> answer, 1 step, cited 3 ids |
| mcp.stdio | 4 tools listed; `get_product` round trip |
| app.build | Gradio Blocks built offline (22 components) |

**10/10 in 2.5 s**, plus the unit suite at **122 passed**. The agent check uses
`ScriptedToolLLM`, so it verifies the loop and tool dispatch without pretending
to measure model quality.

## Cost and latency

- **Embeddings:** 103 products and 58 queries per full eval. The free tier allows
  1,000 items/day; `data/cache/embeddings.json` makes reruns free.
- **Agent eval:** about thirty model calls for ten tasks. M5 and M6 now sum
  Gemini's `usageMetadata` per turn: median **1,863** tokens for the single agent
  and **1,369** for the graph on the easy set, **3,486** and **3,290** on the hard
  set. The graph's router costs a call, but its specialists send smaller tool
  schemas, so the medians are close; one run cannot rank them on cost.
- **Crew:** median eight requests and ~9,006 tokens per question; token counts are
  approximate because CrewAI estimates input tokens for this model. That is
  roughly 2.4-4.8x the graph's measured median, depending on task set.
- **Rate limits:** ~15 generateContent requests/minute on the free tier. The crew
  hit 429s often enough that two final runs include 45-50 s backoff and take
  79-98 s end to end. Median latency is more honest than mean; neither is a
  benchmark.
- **Verification:** zero model calls, zero network calls.

## Threats to validity

- **The author wrote the queries, tasks and system prompt.** The numbers measure
  wiring and grounding against this catalogue, not generalisation.
- **Ten tasks, one run each.** The original task set is at ceiling for the first
  two engines. One grounding difference is an anecdote with a reproduction. The
  hard set produced two step-limit failures on its first run and none on its
  second, which is exactly why a single run cannot rank the engines.
- **No human quality rating yet.** The protocol, blind sheet and scoring script
  exist (`docs/human-eval.md`), but no independent rater has filled the sheet.
  "Grounded" and "passed the task" are still not "helpful".
- **The generated half of the catalogue is synthetic.** Names and specs are
  plausible, not authoritative; the curated sixteen keep their real listings.
- **Labels are partial.** Gold sets are capped at five ids, and for broad queries
  the gold set is the labelled subset, not every relevant product.
- **One model and one version.** `gemini-3.5-flash-lite`, CrewAI 1.15.50,
  LangGraph 1.2, MCP 1.30. Results will drift with upgrades.
- **The grounding checker is ours.** It measures one failure mode: prices absent
  from evidence or from exact pairwise arithmetic. It cannot judge whether the
  recommendation is good.
- **Latency includes rate-limit backoff.** It is a cost signal, not a serving
  benchmark.
- **The live demo is temporary.** It runs behind a Gradio share tunnel with no
  authentication; the link expires and the free Gemini quota is shared with every
  visitor.

## Decisions this evaluation produced

1. **Dense retrieval is the default.** Hybrid and gated fusion stay available but
   off; they lost at every measured setting.
2. **The graph is the default agent.** It routes, restricts tools, and makes its
   checks readable in the trace. The measured win is one grounding failure, and
   the document says so.
3. **CrewAI is a comparison arm, not the product.** A fixed researcher/writer
   pipeline is fast to prototype, but it lost a near-miss in the hand-off and
   spent four times the tool calls.
4. **MCP exposes tools only.** Resources and prompts would add surface without
   teaching a new behaviour here.
5. **Heuristics are fallbacks, not features.** The offline extractor and hashing
   embedder exist so tests and demos run keyless; improving them is not the path
   to better answers.
6. **The hard set is the regression suite that can fail.** The original ten tasks
   stay as a smoke test; the multi-constraint file is where a change is allowed
   to regress visibly.
7. **Deployment is a thin wrapper.** `app.py`, `requirements.txt` and the
   Dockerfile add a bind address, a port from the environment and an optional
   basic-auth pair. No application logic moved.

## Reproduce

```powershell
# no key needed
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m catalog_copilot verify
.\.venv\Scripts\python.exe -m catalog_copilot extract --offline
.\.venv\Scripts\python.exe -m catalog_copilot eval --mode dense --products data/reference/products.json

# needs GEMINI_API_KEY
.\.venv\Scripts\python.exe scripts\eval_agent.py
.\.venv\Scripts\python.exe scripts\eval_agent.py --tasks data/eval/agent_tasks_hard.json --engine graph
.\.venv\Scripts\python.exe scripts\compare_engines.py
.\.venv\Scripts\python.exe scripts\compare_engines.py --tasks data/eval/agent_tasks_hard.json
.\.venv\Scripts\python.exe -m pip install -e ".[frameworks]"
.\.venv\Scripts\python.exe scripts\compare_frameworks.py
.\.venv\Scripts\python.exe scripts\human_eval.py sheet   # then fill the CSV
.\.venv\Scripts\python.exe scripts\human_eval.py score

# demo
.\.venv\Scripts\python.exe -m catalog_copilot.app --share
docker build -t catalog-copilot . && docker run --rm -p 7860:7860 -e GEMINI_API_KEY=$env:GEMINI_API_KEY catalog-copilot
```

Raw reports are local: `data/processed/eval*.json`, `agent_eval*.json`,
`compare_engines*.json`, `compare_frameworks.json`, `human_eval_*.{csv,json}`,
`integration_report.json`.

## What remains

The optional backlog is now mostly done:

- **Token accounting for M5/M6.** Done. `usageMetadata` is summed per turn and
  surfaced in the CLI, app, graph state and eval scripts.
- **A harder task set.** Done. Ten multi-constraint tasks and a scorer that can
  require all products, a shortlist or one item per group.
- **MCP host integration.** Done. `MCPToolbox` lets the real agent discover and
  call the server's tools.
- **Human evaluation.** The protocol, blind sheet and scoring script are done; the
  ratings are not. This is the one optional item that still needs a person.
- **Deployment.** A temporary Gradio share URL is live, and the repo now has a
  root entrypoint, requirements file and Dockerfile. A permanent host still needs
  an account and a secret.

One item remains blocked: **real product photography.** The multimodal stage was
built, but the image-generation tool available here rejected its credentials, and
scraping manufacturer photos would raise licensing questions the repo cannot
answer. The placeholder cards stay, and the offline captioner is documented as a
wiring check rather than a visual gain.

The honest next experiment is not another metric. It is one independent rater
filling the sheet in `docs/human-eval.md`; everything else is already measured to
the limit of a one-person, one-model, ten-task study.
