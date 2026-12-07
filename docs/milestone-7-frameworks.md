# Milestone 7: CrewAI, measured against the hand-built agent

M5 wrote the tool loop by hand. M6 drew the same job as a graph. M7 hands it to
a framework and keeps the experiment fixed: same 103 products, same ten tasks,
same model (`gemini-3.5-flash-lite`), same post-hoc grounding checker.

This is a comparison arm, not a product change. The app still runs the M5 and M6
engines; nothing in the demo depends on CrewAI.

```
question -> researcher (4 tools) -> findings -> writer (no tools) -> answer
```

## What the framework owns

CrewAI 1.15.50 owns the parts M5 wrote by hand:

| job | M5 / M6 | CrewAI |
|---|---|---|
| model loop | `agent.py` | `Crew.kickoff()` |
| tool-call parsing and dispatch | custom Gemini protocol | framework |
| tool schemas | hand-written JSON in `tools.py` | generated from signatures and docstrings |
| hand-off between steps | graph edges | sequential process + `context=[research]` |
| retries | `net.post_with_retry` | framework, plus a replay wrapper for 429s |

Two design differences matter more than the code that disappeared:

- **There are two agents, not one.** The researcher calls tools; the writer
  never does. The writer sees the researcher's findings, not the raw tool
  results. That compresses the evidence before prose, which is the hypothesis a
  role split is supposed to test.
- **There is no router and no reflection.** CrewAI runs a fixed two-task
  pipeline. The researcher always has all four tools, and nothing checks the
  final answer for invented prices. The eval applies the same checker after the
  fact, but the crew gets no chance to repair.

## Integration notes

- **Optional dependency.** `crewai[google-genai]` lives in the `frameworks`
  extra; the core install does not grow. Without the extra, `tests/test_crew.py`
  skips and the rest of the package is unaffected.
- **Tracing is off.** `tracing=False` suppresses the interactive "View trace?"
  prompt that otherwise appears at the end of a batch run and waits 20 s.
- **Sync tools, async handlers.** CrewAI tools are synchronous; our
  `CatalogTools` handlers are async. The eval runs the whole crew in a worker
  thread so `asyncio.run` inside a tool has no running loop to collide with.
- **Free-tier 429s.** CrewAI's native Gemini client retries briefly, but the
  15-requests-per-minute limit outlasts it. `run_crew_with_retry` replays the
  question after the delay the API asks for. Tools are read-only, so replay is
  safe. Replay time is included in the latency column; treat latency as noisy.

## Code size

| implementation | lines | what is in them |
|---|---|---|
| hand-written agent (M5) | 307 | loop, Gemini protocol, tool dispatch, thought signatures |
| LangGraph graph (M6) | 319 | router, four specialists, reflection, prompts |
| CrewAI crew (M7) | 234 | roles, task prose, sync tool wrappers, 429 replay |

All three reuse `tools.py`; the counts exclude it. The crew is shorter, but only
by about 80 lines, because role/goal/backstory prompts are verbose and the
sync bridge and replay wrapper are ours. **LOC is not the finding.** The finding
is that the manual function-calling protocol disappears entirely: no message
loop, no tool-call parser, no `thoughtSignature` bookkeeping.

## Results

Same ten tasks, one run each, immediately after the M5/M6 comparison:

| engine | tasks pass | grounded answers | routes correct | repairs | median tool calls | median tokens | median time | lines |
|---|---|---|---|---|---|---|---|---|
| single agent (M5) | 10/10 | 9/10 | -- | 0 | 1 | 1,863 | 2.0 s | 307 |
| graph (M6) | 10/10 | 10/10 | 10/10 | 1 | 1 | 1,369 | 2.6 s | 319 |
| CrewAI (M7) | 10/10 | 10/10 | -- | -- | 4 | 9,006 | 5.5 s | 234 |

Three readings:

- **The declared metrics tie.** All three engines pass every task, and the crew
  invented no prices. The task set is at ceiling, so this experiment cannot rank
  them on correctness.
- **The crew buys evidence with calls.** Median 4 tool calls against 1 for both
  hand-built engines, and a median of 8 model requests and 9,006 tokens per
  question. `coffee-grinder-under-500` is the extreme: 8 tool calls, 20 requests
  and 34,404 tokens, alternating `search_catalog` and `list_categories`. M5
  answered the same task with one search. With no router, nothing tells the
  researcher that it already has enough evidence.
- **The hand-off can lose the useful part.** In the coffee task the researcher
  found the Philips 3200 LatteGo at $549 -- over budget, but relevant -- and the
  writer reduced the whole run to "nothing matched", dropping the near-miss; the
  separate grinder-plus-maker option that M5 and M6 offered never made it into
  the findings either. The answer is technically true and less useful. The vague
  task shows the same compression benignly: the researcher listed all ten
  categories, the writer kept three.

Latency follows the request count: median 5.5 s against 2.0 s and 2.6 s. Two runs
include rate-limit backoff (78.8 s and 97.9 s); even the uncontended runs are
roughly twice as slow, which is what eight requests instead of two or three
should cost.

### The first run found a bug in this port

The first crew run scored 10/10 on the declared metric and 10/10 on grounding,
but a manual read found two weak answers, one of them wrong:

- **`vague-request-categories`** called `list_categories` and then answered
  "No suitable products were found in the researcher's findings. Please suggest a
  broader request." Instead of listing categories.
- **`coffee-grinder-under-500`** correctly said no all-in-one machine matched,
  but dropped the grinder-plus-maker alternatives that M5 and M6 both offered.

The cause was visible in the code: the writer task did not include the shopper's
question. The writer saw only the researcher's summary, so when the summary
compressed the categories, the writer had nothing to enumerate. That is a bug in
this port, not a CrewAI verdict. Both task descriptions now carry the question,
and the run was repeated. The rerun listed three categories, turning the wrong
answer into a thinner one; the coffee answer still dropped the alternatives.

The episode also exposes a blind spot in the metric. `vague-request-categories`
has an empty `expect_any`, so any non-empty answer passes. An optional
`expect_text_any` check ("backpacks", "cameras", ...) would have caught it. The
task file is deliberately unchanged so the three engines stay comparable; the
miss is recorded here instead. The first run's answers are kept locally in
`data/processed/compare_frameworks_v1.json`.

## What this comparison cannot say

- **Ten tasks, one run each.** The task set is at ceiling for the first two
  engines, so it cannot separate pass rates. A single grounding difference is an
  anecdote with a reproduction, not an effect size.
- **The checker is ours.** It was written for M6 and applied post hoc to the
  crew. That is fair in the sense that all engines face the same rule, but it
  measures one failure mode only.
- **Latency is contaminated by rate limits.** Two final-pass runs include 45-50 s
  backoff and take 79-98 s end to end. Medians are more honest than means;
  neither is a benchmark.
- **LOC is not effort.** Comments, prompts and docstrings dominate all three
  files. A fairer question is which code you have to understand to change
  routing or add a check.
- **It is not a route-for-route port.** M6 has a router, four specialists and a
  reflection step. The crew is a fixed researcher -> writer pipeline. CrewAI's
  Flow API could reproduce the graph, but that would be a different comparison
  (and more code). This measures the framework's native crew abstraction, not
  its ceiling.
- **One process.** Sequential only; no memory, planning, hierarchical process or
  delegation. Those are CrewAI features this comparison did not exercise.
- **Token counts are now comparable.** M5 and M6 report Gemini's own usage
  metadata (medians 1,863 and 1,369 on the easy set); the crew's 9,006 is roughly
  2.4-4.8x depending on which hand-built engine and task set you compare.
- **Crew token counts are approximate.** CrewAI warned that it was estimating input
  tokens (one per four characters) because `gemini-3.5-flash-lite` is not in its
  token-count table. Treat 9,006 as an order of magnitude, not a bill.
- **One version.** CrewAI's API surface moves quickly; 1.15.50 is what was
  measured.

## Verdict

The graph stays the default. Not because CrewAI produced fewer correct answers --
it did not. Because the advantages this experiment exposed are the graph's:
a router that narrows the tool surface, a step budget that does not browse in
circles, and a reflection step whose failures are readable in the trace.

CrewAI's 234 lines are a real productivity win for a fixed role pipeline. If the
product needs a researcher/writer split, this is the fastest way to prototype
one, and the framework's defaults (tool schemas from docstrings, sequential
hand-off) are pleasant. It is a poor fit when correctness depends on not losing a
near-miss between two agents, or when different questions need different tools
and different checks. Those are exactly the cases M6 was built for.

## Run it

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[frameworks]"
.\.venv\Scripts\python.exe scripts\compare_frameworks.py
.\.venv\Scripts\python.exe scripts\compare_frameworks.py --limit 1   # smoke test
```
