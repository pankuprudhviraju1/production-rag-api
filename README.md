# Hybrid search and reranking · v2

Ask a question about a text PDF and get a sentence from the source, with the original filename, page number and surrounding passages. The reader can decline a question. All three models run locally on CPU.

## Run with Python 3.13

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m rag.download
python -m pytest -q
uvicorn rag.api:app --port 8000
```

Open [the interactive API](http://127.0.0.1:8000/docs) or run these commands from another terminal in the repository.

```sh
curl -F 'file=@examples/Fieldwork Handbook.pdf' http://127.0.0.1:8000/api/documents
curl http://127.0.0.1:8000/api/ask -H 'Content-Type: application/json' \
  -d '{"question":"What is the daily meal allowance for travel?"}'
```

Expect “The daily meal allowance for travel is $65 per person, including taxes and tips.” on page 2. Try [the other examples](examples/README.md), including a question with no evidence.

## How it works

1. Extract selectable text per page with pypdf. Split at 224 WordPiece tokens with 40 tokens of overlap so each window fits the encoder and retains one page number.
2. Mean-pool and normalize MiniLM vectors. Store the chunks and 384-dimensional vectors in SQLite under `.data/`. Identical uploads reuse the original record. Original PDF bytes are discarded.
3. Retrieve candidates by cosine similarity and BM25, fuse the two rankings and rerank with a cross-encoder. Send up to five passages above the similarity floor to a SQuAD2 reader. It selects the strongest span over the null answer, then returns the surrounding sentence with whitespace normalized. Low evidence yields an abstention.
4. Set `document_id` in the question to scope search. List and delete indexed files via `/api/documents` and `/api/documents/{id}`.

This stage is for local use with trusted English PDFs. There is no OCR. A relevant passage can still lead to the wrong answer, so check the cited context.

## Compare retrieval strategies

Use `POST /api/search` for passage rankings alone. Both `/api/search` and `/api/ask` accept the same options. The response retains `score` for cosine similarity and exposes the BM25 score, fused score and reranker logit where applicable. These numbers are on different scales.

| Mode | Ranking |
| --- | --- |
| `vector` | v1 baseline, exact cosine over normalized embeddings |
| `hybrid` | Top 50 vector and top 50 matching BM25 passages combined by weighted reciprocal rank fusion |
| `rerank` (default) | Score the top 20 fused candidates jointly with the question using an MS MARCO cross-encoder, then return the best `k` |

```sh
curl http://127.0.0.1:8000/api/search -H 'Content-Type: application/json' \
  -d '{"question":"Which travel form is TRV-08?","mode":"hybrid","keyword_weight":0.6,"k":3}'
```

BM25 preserves identifiers like TRV-08 alongside their components. Each ranking contributes its weight divided by 60 plus the one-based rank, with no contribution from missing passages. The keyword weight defaults to 0.5 and the vector weight is its complement. The memory index rebuilds after writes. Run one API process per library.

## Model credits

The download command verifies SHA-256 digests against pinned revisions. Weights are downloaded separately. [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) provides embeddings. [deepset MiniLM SQuAD2](https://huggingface.co/deepset/minilm-uncased-squad2) (CC BY 4.0, [ONNX conversion by lquint](https://huggingface.co/lquint/minilm-uncased-squad2-onnx)) provides answer spans. No model weights have been modified here.

[MS MARCO MiniLM L6 v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) provides pairwise relevance scores.
