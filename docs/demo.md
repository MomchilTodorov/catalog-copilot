# Demo script

A five-minute walkthrough of Catalog Copilot, from the committed data to the MCP
boundary. The first two minutes need no API key; the agent section does.

Run everything from `catalog-copilot/` with the virtual environment's Python.

If you only need a link, the current temporary demo is
<https://333f3ff5f06b6b890a.gradio.live>. It runs the same code with a free-tier
key; the link expires and is not authenticated.

## Before you start

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m catalog_copilot verify
```

Expected: **130 passed**, then **10/10 checks passed in ~2.5 s**. `verify` touches
the committed data, the offline extractor, the index, retrieval, the tools, a
scripted agent loop, the MCP subprocess and the Gradio app. It makes no model
calls, so it is the fastest way to prove the repository is healthy.

If a check fails, stop here: the report names the stage.

## 1. Search, offline (60 s)

```powershell
.\.venv\Scripts\python.exe -m catalog_copilot.app
```

Open http://127.0.0.1:7860 and search:

> noise cancelling headphones for flights under 400

Point out:

- the header says **offline (hashing embeddings)** and **103 products** if no key
  is configured;
- results include the Sony WH-1000XM5 at $349.99 and the Bose QuietComfort SE at
  $249.00;
- the score is shown per result, and the source id is visible under each card.

The point to say: *this is the same catalogue the agent uses; retrieval is not a
mock.*

With a key, the header changes to **Gemini (gemini-3.5-flash-lite)** and the
rankings improve (dense retrieval is the measured default).

## 2. The agent, with a key (90 s)

In the same app, open the **Agent** tab. Keep the engine on **graph** and ask:

> Compare the Sony WH-1000XM5 with the Bose QuietComfort SE for commuting.

Point out in the trace:

```
route: compare (...)
tools: search_catalog, search_catalog, compare_products
cited: sony-wh-1000xm5, bose-quietcomfort-se
reflection: clean
```

The route narrows the tool surface; the citations are products that actually
passed through a tool; reflection checked the answer before returning it.

Switch the engine to **agent** and ask the same question. It also works, but the
trace has no route and no reflection step -- that is the M5/M6 difference, not a
bug.

If you prefer the terminal:

```powershell
.\.venv\Scripts\python.exe -m catalog_copilot ask "compare the Sony WH-1000XM5 with the Bose QuietComfort SE" --engine graph --trace
.\.venv\Scripts\python.exe -m catalog_copilot ask "coffee grinder under 500" --engine agent --trace
```

The coffee question is the useful one: it shows a near-miss (the Philips 3200 at
$549) and an alternative (a grinder plus a maker) rather than a flat "nothing
matched".

## 3. The MCP boundary (90 s)

Terminal A, start a restricted server:

```powershell
.\.venv\Scripts\python.exe -m catalog_copilot.mcp_server --transport http --port 8765 --allow search_catalog,get_product
```

Terminal B, discover and call:

```powershell
.\.venv\Scripts\python.exe -m catalog_copilot.mcp_client --url http://127.0.0.1:8765/mcp --list
.\.venv\Scripts\python.exe -m catalog_copilot.mcp_client --url http://127.0.0.1:8765/mcp get_product --arg product_id=sony-wh-1000xm5
```

Expected: only `search_catalog` and `get_product` are listed, and the product
record comes back as JSON.

Now call a tool that was not allowed:

```powershell
.\.venv\Scripts\python.exe -m catalog_copilot.mcp_client --url http://127.0.0.1:8765/mcp compare_products --arg product_ids=sony-wh-1000xm5
```

Expected: a protocol error, non-zero exit:

```
tool 'compare_products' is not permitted on this server; allowed: get_product, search_catalog
```

The point to say: *the model-facing tool surface is unchanged; MCP only changes
who can reach it. Discovery hides the denied tool, and a direct call fails
closed.*

Stop the server with Ctrl+C.

## 4. The numbers (60 s)

```powershell
.\.venv\Scripts\python.exe -m catalog_copilot eval --mode dense --products data/reference/products.json
```

Expected on a keyed run: **92.4% Recall@5, 0.867 MRR** on 58 labelled queries.
The committed `data/processed/eval.json` has the full report. If the free-tier
quota is exhausted, skip this step: the numbers are in
[`eval-report.md`](eval-report.md).

Three claims to make, in order of confidence:

1. Dense retrieval is the measured default. Hybrid fusion lost at every weight
   tried, and the code stays because that result is worth reproducing.
2. The graph and the single agent both pass all ten declared tasks; the graph
   grounds one more answer. That is a small, specific win, not a general claim.
3. The CrewAI crew also passes, at roughly four times the tool calls and eight
   model requests per question. The graph stays the default.

## If you have three minutes

Skip the keyed sections and run:

```powershell
.\.venv\Scripts\python.exe -m catalog_copilot verify
.\.venv\Scripts\python.exe -m catalog_copilot.app
```

Search once in the UI, then show `docs/eval-report.md` for the measured results.
The keyless path still demonstrates extraction, retrieval, the tool surface, the
agent loop, MCP and the UI.

## Troubleshooting

| symptom | cause | fix |
|---|---|---|
| `No API key found` in the Agent tab | no `.env` key | add `GEMINI_API_KEY=...` or stay on the Search tab |
| 429 / long pause | free-tier rate limit (~15 req/min) | wait; the client backs off and replays, and latency includes it |
| `port 8765 already in use` | an old MCP server | stop it or pass `--port 8766` |
| app shows fewer than 103 products | `data/processed/products.json` is stale or missing | it falls back to `data/reference/products.json`; rerun `extract` |
| `verify` fails at `app.build` | Gradio changed its Blocks API | the failure detail names the exception; the other nine checks still run |
| MCP client rejects `--args` | PowerShell strips JSON quotes | use repeatable `--arg key=value`, or escape the JSON quotes |
