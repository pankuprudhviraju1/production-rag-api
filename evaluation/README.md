# Offline evaluation

From the repository root, install the Python requirements, activate your environment and run the following commands.

```sh
python -m rag.download
python -m evaluation.run --check --output /tmp/rag-results.json
```

Omit `--output` to replace [the reference report](results.json). The runner uses a temporary SQLite database and disables the optional remote model. Each query has an individual rank for each mode. A missing top-five result appears as `null`.

## Reference run

The run used macOS on Apple silicon, CPU inference and the pinned models. Each group contains 20 queries. The middle three columns count questions whose labeled passage appeared among the first five results.

| Mode | Codes | Names | Paraphrases | Recall@5 | MRR@5 | Retrieval p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vector | 19 | 20 | 18 | 95.00% | 0.7192 | 1.449 ms |
| Hybrid | 20 | 20 | 16 | 93.33% | 0.6203 | 1.457 ms |
| Rerank | 20 | 20 | 19 | 98.33% | 0.7325 | 46.575 ms |

Reranking found two more passages overall than vector search, with about 45 ms of additional p95 latency. For example, the passage for asset `LAB-0081` went from outside the top five to second with hybrid search and first with reranking. On the late-night taxi question, reranking dropped the correct passage from third to outside the top five.

All seven answerable handbook questions passed the answer and citation checks. The reader abstained on all three unsupported questions. [Answer scope tests](../tests/test_focused_answers.py) also compare the full answer and citation against the expected value on synthetic forms and prose, over both JSON and server-sent events. These separate tests catch answers that include the right value along with unrelated facts.

## What changed

An initial run found only nine of the 20 paraphrases with hybrid search and 12 with reranking. Matches on common words could push semantic matches out of the candidate pool. We filtered common English function words from BM25 queries and reserved three of the 20 reranking slots for the strongest vector matches when dense search is enabled. The table shows the rerun on the same examples. This makes the corpus a development and regression set. Use independent labels from your application to estimate production quality.

## Measurement and CI

- [The synthetic corpus](corpus.tsv) contains 60 questions paired with their relevant passages and 30 extra distractors, including similar product codes and names. Only the passage column is indexed. Each row after the header has a one-based page number. The runner embeds the 90 passages once and calls `Pipeline.retrieve` with `k=5` for each mode.
- Recall@5 is the fraction of questions whose single labeled passage appears in the top five. MRR@5 averages one divided by its rank, counting misses as zero.
- Each mode gets a warm-up query. Every measured call re-encodes its question with an empty query cache. The p95 is the 57th fastest of 60 sequential calls. Timing excludes model startup, ingestion, the answer reader and HTTP. Hardware and load affect latency.
- A separate test indexes [the handbook](../examples/Fieldwork%20Handbook.pdf) through the PDF pipeline and runs `Pipeline.ask` with reranking. A supported answer must contain the expected phrase and match a verbatim quote on the expected file and page after whitespace normalization. An unsupported answer must return the abstention message with no citations.
- `--check` requires Recall@5 and MRR@5 of at least 0.90 and 0.65 for vector and rerank, and 0.85 and 0.55 for hybrid. It also requires at least nine passing handbook cases and all three abstentions. Latency is informational.
