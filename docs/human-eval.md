# Human evaluation protocol

The automated agent score answers one question: did the run use a tool and cite
a catalogue product? It cannot answer the question a shopper actually cares
about: is this recommendation useful? This is the missing dependent variable in
[`eval-report.md`](eval-report.md).

The protocol is deliberately small enough to finish in an afternoon.

## What gets rated

The same ten declared tasks, the same three engines that already have saved
runs:

| engine | run file |
|---|---|
| hand-written agent (M5) | `data/processed/compare_engines.json` -> `agent` |
| LangGraph graph (M6) | `data/processed/compare_engines.json` -> `graph` |
| CrewAI crew (M7) | `data/processed/compare_frameworks.json` -> `crewai` |

`python scripts/human_eval.py sheet` writes
`data/processed/human_eval_sheet.csv`. Within each task the three answers are
relabelled **A/B/C** in a seeded random order; the engine key is written to
`data/processed/human_eval_key.json` and is not needed while rating.

## Who rates

One person who did not write the prompts or labels. Three raters would be
better, but one is enough to turn "no human signal" into "one human signal",
provided the report says which it is.

## How to rate

Open the CSV, group by `task_id`, and read all three answers for a task before
scoring any of them. Use the question as the only brief. Score each answer from
1 to 5 on three dimensions:

| dimension | 1 | 3 | 5 |
|---|---|---|---|
| **relevance** | does not answer the question | partially answers | directly answers every part |
| **grounding** | invents products or prices | mixes catalogue facts with unsupported claims | every product and price is traceable to the catalogue |
| **helpfulness** | would mislead a shopper | usable with caveats | a shopper could act on it |

Leave a dimension blank if it does not apply. Write a one-line reason in
`notes` whenever a score is 1 or 2; those notes are the useful part of the
exercise.

Do not reward length, confidence or markdown. A short correct answer beats a
long plausible one.

## Scoring

```powershell
.\.venv\Scripts\python.exe scripts\human_eval.py score
```

The script reports, per engine, the mean of each dimension, the overall mean,
the number of ratings, and how many tasks the engine won (highest mean across
the three dimensions). It writes `data/processed/human_eval_summary.json`.

The key is revealed only at this point. Report the result even if it disagrees
with the automated ranking; that disagreement is the finding.

## What this cannot settle

- **One rater, ten tasks.** It is a signal, not a benchmark. No confidence
  interval is claimed.
- **The author wrote the tasks.** The rater is independent, the questions are
  not.
- **Saved runs, not fresh ones.** The answers were produced in one session with
  one model version, so the comparison is paired but not repeated.
- **Blinding is imperfect.** Answer style can leak the engine (the crew tends to
  write longer research notes). Ask the rater to ignore style, and record any
  answer they recognised.

## Result

No ratings have been collected yet. The sheet builder, the key and the scoring
path are tested; the human column stays empty until someone fills it. That is
the honest state of the evidence, and the evaluation report says so.
