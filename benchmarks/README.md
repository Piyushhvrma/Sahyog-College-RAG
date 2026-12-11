# Retrieval benchmark

This benchmark is offline and reproducible. It scores the search pipeline in this checkout, or in an exported older `app/` tree, against `retrieval_dataset.json`. The dataset (version 2) has 94 queries: exact, concept, paraphrase, topic, subject, comparison, table, OCR, cross-document, repeated-question and unanswerable queries, including 18 on the 10 papers approved on 2026-12-12.

```
python -m benchmarks.run --snapshot DIR [--mode keyword|vector|hybrid] [--src OLD_TREE] [--rechunk] [--set KEY=VALUE] --out result.json
python -m benchmarks.run --snapshot DIR --validate-atlas --out atlas.json     # live, read-only
```

## How it works

* **The snapshot.** `DIR/documents.json` and `DIR/chunks.json` hold the approved corpus, with embeddings, exported read-only from MongoDB. They are not in git, because they contain document text.
* **The queries.** They run against a mongomock database with two engines:
  * a lexical engine that emulates the Atlas `lucene.standard` index (validated against live Atlas: identical hit counts on all 59 queries, mean top-10 overlap 0.995);
  * exact cosine search over the stored vectors.
* **Query vectors.** They are cached in `DIR/embedding_cache.json`. Gemini is called only with `--allow-gemini`, and the number of remote calls is reported.
* **Gold relevance.** A query's evidence is a set of regexes, so gold pages are the pages whose text matches them. Copies of the same page across compilations are grouped (`distinct_recall@10`), so deduplication is not penalised.
* **Portal emulation.** "Delivered" metrics use what the portal actually sends to the model: `top_k` 5 (10 for overview queries), 1,800 characters per passage and 9,000 characters in total.
* **Metrics.** `metrics.py` is unit-tested in `tests/test_benchmark_metrics.py`.

`--mode vector` makes the keyword leg return nothing, so only vector search ranks; `--vector` is the same as `--mode hybrid`. `numpy` is needed only for the vector modes. It is not a service dependency.

## Results, 2026-12-12

The corpus: 371 approved documents and 2,250 chunks. Of the 94 queries, 82 are answerable and 12 are out of corpus. The offline runs and the live Atlas runs (`$search` plus `$vectorSearch`, read-only) agree to within 0.003 on every metric below.

| Mode | R@5 | R@10 | P@5 | MRR | Delivered evidence | Exact R@10 / MRR | Out of corpus with no sources | Live p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| Keyword only (production today) | 0.603 | 0.548 | 0.684 | 0.786 | 0.817 | 0.786 / 0.929 | 9 / 12 | 194 / 350 ms |
| Vector only | 0.609 | 0.600 | 0.516 | 0.771 | 0.829 | 0.679 / 0.714 | 12 / 12 | 181 / 249 ms |
| **Hybrid with floors (this code)** | **0.746** | **0.732** | 0.648 | **0.902** | **0.951** | **0.875 / 0.929** | **12 / 12** | 387 / 582 ms |
| Hybrid without floors | 0.768 | 0.775 | 0.600 | 0.883 | 0.988 | 0.911 / 0.845 | 0 / 12 | (offline only) |

Notes:
- Latency excludes the Gemini query embedding, which measured 540–1,760 ms live (a cache serves repeated queries).
- On exact questions, hybrid is never below keyword-only: it is equal on 11 and better on 3.
- The floors cost 3 answerable queries (E6, S2, N9) their only evidence, because the relevant pages score below the floor.
- Fusion weights of 1.5 for either leg changed no metric by more than 0.007, so the weights stay 1:1.

**How the floors were set.**
- `RELAXED_MIN_SCORE` 0.81: every out-of-corpus relaxed-keyword hit scored ≤ 0.807. Every answerable relaxed query kept at least one relevant hit ≥ 0.811.
- `VECTOR_MIN_SCORE` 0.82: the out-of-corpus top-1 maximum was 0.819.

These floors were fitted on this dataset, so the dataset is not an independent test of them.

**Validation on held-out queries** (live, `validation_queries.json`, written and checked against the corpus text before they were run):
- Hybrid returned no sources for 14 of the 16 truly out-of-corpus questions; keyword-only did so for 11.
- `SEMANTIC_MIN_MARGIN` was added after the first held-out set exposed "hostel curfew at NIT Raipur", whose flat profile matches every paper header. The second set was written afterwards.
- The remaining misses are "M.Tech fee structure at NIT Raipur", where relaxed hits score 0.81 or more, and "placement record of NIT Raipur CS students", which matches an OCR'd advert page.
- In-corpus paraphrases were answered with evidence 10 of 13 times by hybrid and 5 of 13 by keyword-only.

The portal's prompt rule 11 ("if none of the passages is about the question, say so and cite none") remains the second line of defence.
