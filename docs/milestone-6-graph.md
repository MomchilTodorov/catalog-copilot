# Milestone 6: LangGraph orchestration

M5 was one loop with four tools. M6 keeps the tools and changes the control
flow: a router sends each question to a specialist, and a deterministic
reflection step checks the answer before it is returned.

```
                     +--> lookup  (search_catalog, get_product) --+
                     |                                            |
question --> route --+--> compare (search_catalog, compare_products) --+--> reflect --+--> answer
                     |                                            |         |
                     +--> browse  (list_categories) ---------------+         | problem
                     |                                            |         v
                     +--> general (all tools) --------------------+      repair (once)
```

`catalog_copilot/graph.py`, about 250 lines including prompts.

## The three ideas

### 1. The router is a small, checkable model call

`LLMRouter` asks for one JSON object with a `route` enum and a one-sentence
reason. The reason is not decoration: it appears in the trace and makes a bad
route explain itself.

If the model is unavailable or returns an invalid route, a keyword heuristic
takes over (`compare`/`vs`/`versus`, `what categories`/`what kinds`, else
`lookup`). That keeps the graph runnable offline and makes tests deterministic.

**Measured route accuracy: 10/10** on the task set.

### 2. Specialists have smaller tool surfaces

| route | tools | why |
|---|---|---|
| `lookup` | search, detail | one product or one search |
| `compare` | search, compare | never needs full detail records |
| `browse` | categories | must not recommend from memory |
| `general` | all four | the M5 agent, as a fallback |

This is enforcement, not suggestion: `Agent(tool_names=...)` only offers those
declarations to the model, and a call to anything else comes back as
`{"error": "tool ... is not available on this route"}`. `tests/test_agent.py`
scripts exactly that.

The bet is that fewer choices make wrong choices rarer. On these ten tasks the
bet is untested against a control -- a useful next experiment would run the
specialist prompts with all four tools and compare.

### 3. Reflection is deterministic

`reflect()` does not ask another model. It checks three things:

1. the answer is not empty;
2. `lookup` and `compare` cite at least one product;
3. every dollar amount in the answer is in the tool results -- **or in the
   shopper's own question**.

Check 3 is the interesting one, and the first live run taught it a lesson. The
question "headphones under 400 dollars" produced an answer saying "under
$400.00"; the checker called that an invented price and forced a pointless
repair. Fix: parse budget phrases (`under`, `below`, `less than`, `up to`,
`max`, `around`) and the `$` amounts in the question, and treat those as
allowed. The question owns its own numbers.

The checker is strict on purpose about *derived* prices. The single agent's
compare answer said the Sony was "$100 cheaper" (the difference is $100.99); the
graph's compare specialist did not. A rounded derivation is exactly where
arithmetic errors hide, so it is flagged rather than excused.

`reflect` returns a problem string; a non-empty result triggers **one** repair
run with the problem appended to the question. A second failure is reported, not
retried forever. `first_reflection` is kept in state so the trace can show what
was fixed.

## Results

Same ten tasks as M5, run back to back, same catalogue and model:

| engine | tasks pass | grounded answers | routes correct | repairs | median steps | median tokens | median time |
|---|---|---|---|---|---|---|---|
| single agent (M5) | 10/10 | 9/10 | -- | 0 | 1 | 1,863 | 2.0 s |
| graph (M6) | **10/10** | **10/10** | **10/10** | 1 | 1 | **1,369** | 2.6 s |

Two honest readings:

- **The graph did not win on task completion** -- both engines passed everything,
  so the task set is at ceiling and cannot separate them.
- **It won on grounding by one answer.** The single agent's compare reply
  contained a rounded "$100 cheaper"; the graph's did not. One answer is a thin
  result, and the graph's own reflection would also have flagged it if it had
  occurred. This is a small, specific win, not a general claim that graphs write
  better prose.

The medians hide rate-limit outliers: individual runs took 45-50 s when a 429
backoff kicked in. Latency is not a reliable comparison on the free tier.

Token use is closer than the architecture suggests: the graph spent a median of
1,369 tokens against the agent's 1,863. The router adds one small call, but each
specialist sends a smaller tool schema, and the compare route does not carry the
other three tools' descriptions. One run is not a cost benchmark; it is enough to
show the extra layer did not double the bill.

## What the graph costs

- **One extra model call per question** for routing.
- **A second specialist run** only when reflection finds a problem.
- **More code and more state.** The M5 loop fits in one screen; the graph needs
  a state schema, node functions, and edges. That is worth it when routes need
  different tools or checks; it would not be worth it for one route.

## What is still weak

- **Reflection checks grounding, not quality.** A grounded answer can still be
  badly argued. A rubric-based judge would be a model grading a model; that is a
  different experiment with its own biases.
- **The router sees only the question.** It cannot use conversation history
  because there is none.
- **Repair cannot change the evidence.** It re-runs the same tools. If the first
  search was wrong, the repair inherits the wrong evidence.
- **The task set is authored by the same person as the system.** Treat the
  numbers as regression tests, not a benchmark.

## Run it

```powershell
.\.venv\Scripts\python.exe -m catalog_copilot ask "compare the Sony WH-1000XM5 with the Bose QuietComfort SE" --engine graph --trace
.\.venv\Scripts\python.exe scripts\compare_engines.py
```

The app's Agent tab has an **engine** switch: `agent` is M5, `graph` is M6.
