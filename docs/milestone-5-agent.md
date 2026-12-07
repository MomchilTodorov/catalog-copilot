# Milestone 5: the tool-calling agent

The retrieval milestones gave the model a list of products. This one gives it
tools and lets it decide what to ask for. That inversion is the whole milestone:
the agent is not a better prompt, it is a different control flow.

## The loop

```
question
   |
   v
+------+   tool calls?   +--------+   result    +------+
| LLM  | --------------> | tool   | ----------> | LLM  |
+------+                 | call   |             +------+
   |                     +--------+                 |
   | no tool calls                                  |
   v                                                v
answer  <-------------------------------------------+
```

`catalog_copilot/agent.py` implements exactly this, in about eighty lines of
loop. No LangChain, no LangGraph, no hidden state. M6 introduces LangGraph, and
the point of writing the loop by hand first is that every state transition in
the framework will then have a name you recognise.

The neutral message format is deliberately small:

| role | carries |
|------|---------|
| `user` | `text` |
| `assistant` | `text` and/or `tool_calls` |
| `tool` | `name` and `result` |

Providers disagree about how to encode this, so translation is isolated in
`to_gemini_contents`. Gemini, for example, has no `tool` role: a function
response is a *user* turn whose part is `functionResponse`.

## The tool surface is the API

The model never sees the code. It sees four strings and four JSON schemas:

| tool | when the model should use it |
|------|------------------------------|
| `search_catalog` | any shopping request; supports category and price filters |
| `get_product` | the shopper asks for detail on one result |
| `compare_products` | "which of these is better?" |
| `list_categories` | the request is vague, or it needs a valid category value |

Two rules shaped `tools.py`:

1. **Return data, not prose.** A tool that returns a sentence has opinions the
   model cannot inspect or cite. Tools return ids, prices, specs.
2. **Errors are values.** An unknown id returns `{"error": ..., "hint": ...}`;
   only bugs raise. A model that receives a traceback cannot recover, a model
   that receives `valid_categories` can.

`AgentRun.cited_ids` is the audit trail: product ids that actually passed
through a tool in this conversation. It is not proof the prose is correct, but
it is a cheap check that nothing was invented.

## Two failure modes, handled

- **A model that keeps calling tools.** `max_steps=6`; on exhaustion the answer
  says it stopped, and `AgentRun.truncated` is true (the CLI exits 1).
- **An unknown tool or bad arguments.** Returned to the model as data, so the
  next turn can correct itself. Covered by a test that scripts exactly that.

## Three bugs the first real run found

Tests passed before the first live call. Then the live call failed three times,
each time for a reason worth keeping.

### 1. Gemini 3 requires `thoughtSignature`

```
400 INVALID_ARGUMENT: Function call is missing a thought_signature in
functionCall parts.
```

Gemini 3 attaches an opaque signature to every function call and rejects the
follow-up turn if it is not echoed back on the same part. The fix is one field:
`ToolCall.thought_signature`, read from `part["thoughtSignature"]` and written
back into the translated part. Nothing about it is documented in the function
calling tutorial; the error message is the documentation.

### 2. Structured output cannot express a free-form dict

`Product.attributes` is `dict[str, str]`. Gemini's response-schema subset has no
`additionalProperties`, so the schema compiled to `{"type": "object",
"properties": {}}` and the model could never fill it. Every extracted product
had empty attributes.

The fix is a boundary type, not a prompt tweak:

```python
class AttributePair(BaseModel):
    name: str
    value: str

class ExtractedProduct(Product):
    attributes: list[AttributePair]
```

`_once` folds the pairs back into the dict the domain model wants. The general
lesson: when a provider's schema language is smaller than yours, change the
wire shape, not the domain model. A before-validator also accepts the old dict
shape, because models occasionally ignore the schema anyway.

### 3. A result field called `id` that was not the id

The first `search_catalog` returned `id` = the supplier's `source_id` and
`product_id` = the catalogue id. A model asked to "get product 12" would pass
the wrong one to `get_product`. The tool now returns `id` (catalogue id) and
`source_id` separately, and nothing else. Tool output is an interface; ambiguous
field names are bugs even when the tests pass.

## What the agent actually did

Commuting question, five steps, no prompt engineering after the fact:

```
1. search_catalog({"query": "Sony WH-1000XM5"})
2. search_catalog({"query": "Bose QuietComfort SE"})
3. compare_products({"product_ids": ["sony-wh-1000xm5", "bose-quietcomfort-se"]})
4. get_product({"product_id": "sony-wh-1000xm5"})
5. get_product({"product_id": "bose-quietcomfort-se"})
```

It searched each product by name instead of using one broad query, then compared,
then fetched detail. That is not the cheapest path -- one `search_catalog` plus
`compare_products` would do -- but it is a valid one, and the trace makes the
inefficiency visible. A later step could score paths, or the system prompt could
say "prefer one search and compare"; neither is needed to prove the loop works.

## The agent eval

Ten tasks in `data/eval/agent_tasks.json`, scored by `catalog_copilot/agent_eval.py`.
A task passes only if the required tools were called, at least one acceptable
product id was cited, the loop did not hit its step limit, and the answer is not
empty. The checks are blunt on purpose: they cannot judge prose, but they catch
the failure that matters -- answering without consulting the catalogue.

```
10/10 agent tasks pass
```

| task | steps | cited |
|------|-------|-------|
| headphones under 400 | 1 | 2/3 |
| laptop for university | 1 | 3/3 |
| compare two headphones | 5 | 2/2 |
| vague request -> categories | 1 | - |
| product detail | 2 | 1/1 |
| monitor for photo editing | 2 | 3/5 |
| marathon running shoes | 1 | 4/4 |
| coffee grinder under 500 | 2 | 4/4 |
| weekend backpack | 1 | 1/4 |
| smartwatch under 300 | 3 | 2/2 |

Two honest caveats. The tasks were written by the same person who wrote the
system prompt, against the same catalogue, so this measures wiring and grounding,
not generalisation. And a pass requires *one* acceptable citation, not the best
answer; the `cited 1/4` rows show that a task can pass while ignoring three good
options. The value is regression detection: when a prompt or tool change breaks
a route, the failure list says which one.

Run it with `python scripts/eval_agent.py` (about thirty model calls).

## Run it

```powershell
# needs GEMINI_API_KEY in .env
.\.venv\Scripts\python.exe -m catalog_copilot ask "noise cancelling headphones for flights under 400" --trace
.\.venv\Scripts\python.exe -m catalog_copilot.app    # "Agent" tab
```

The app builds its index from `data/processed/products.json` when present and
falls back to the committed `data/reference/products.json`, so the Search tab
works offline. The Agent tab needs a key and says so instead of crashing.

## What is deliberately missing

- **No streaming.** The answer appears when the loop ends.
- **No memory across questions.** Each `Agent.run` starts from a fresh message
  list; that is a product decision, not an oversight.
- **No parallel tool calls.** Gemini can return several calls in one turn and the
  loop executes them in order; nothing depends on the order today.
- **Cost is measured, not bounded.** `max_steps` still bounds the damage, and the
  loop now sums Gemini's `usageMetadata` into `AgentRun.usage`. The ten-task run
  used a median of 1,863 tokens per question (26,807 total). The trace prints it,
  and `compare_engines.py` uses the same field for the M5/M6 comparison.
