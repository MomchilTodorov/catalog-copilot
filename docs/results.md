# Retrieval results log

Every number here is produced by `catalog eval` against the 20 labelled queries
in `data/eval/queries.json`. Reports are written to `data/processed/eval_*.json`.

## Experiment 1: embedding model and image captions

| setup | embedder | captions | Recall@5 | MRR |
|-------|----------|----------|----------|-----|
| A | hashing (512d) | none | 100% | 0.877 |
| B | hashing (512d) | offline echo | 100% | 0.843 |
| C | Gemini (768d) | none | 100% | **1.000** |
| D | Gemini (768d) | Gemini vision | 100% | 0.975 |

### What it shows

1. **The embedding model is the single biggest lever.** Swapping hashing for
   Gemini moved MRR 0.877 -> 1.000 (+0.123) with no other change. Every synonym
   failure ("lightweight laptop" -> MacBook, "portable computer" -> MacBook)
   disappeared.
2. **Captions that add no information make retrieval worse.** Both caption
   variants cost MRR. With Gemini embeddings the drop is 1.000 -> 0.975; with
   hashing it is 0.877 -> 0.843. A caption that restates the product name is
   noise, and noise dilutes the vector.
3. **The multimodal stage is data-blocked, not code-blocked.** The "images" are
   generated cards containing the product name as text, so Gemini correctly
   described them as *"an image featuring text that reads 'Sony WH-1000XM5'"*.
   There is no colour, material, or form factor to extract. Real photos would
   give the caption something to add.

### Caveats

- **Corpus is 16 documents, k=5.** Recall@5 retrieves 31% of the catalogue, so
  100% recall is guaranteed and meaningless. MRR is the only informative metric,
  and at 1.000 it is now saturated too. The next milestone must grow the corpus
  before any further retrieval work can be measured.
- One query was not rank-1 in setup C: "full-frame camera for video and photos"
  returned the Fujifilm before the Canon. Both are full-frame-capable hybrids;
  the label is arguably ambiguous.

## How to reproduce

```powershell
python -m catalog_copilot extract                 # Gemini 3.5 Flash Lite
python -m catalog_copilot caption                 # Gemini vision
python -m catalog_copilot eval --products data/processed/products.json
python -m catalog_copilot eval --products data/processed/products_captioned.json
```
