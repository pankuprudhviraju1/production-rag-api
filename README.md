# AskFolio

**Ask a question and check the answer on the original page.** Upload a PDF, scan or image, then follow the citation to the highlighted passage. Three small models run on CPU. The default setup needs no API key, GPU or external database.

[Try the live demo](https://folio-rag-prudhvi.vercel.app/) · [Explore the API](https://folio-rag-prudhvi.vercel.app/docs) · [Compare retrieval methods](evaluation/README.md)

[![Open AskFolio and ask a question about the sample handbook](docs/workspace.png)](https://folio-rag-prudhvi.vercel.app/)

[See a citation](docs/citation.png) · [View analytics](docs/analytics.png)

## Try it online

[Open AskFolio](https://folio-rag-prudhvi.vercel.app/) and choose the travel allowance question. Follow the citation to see the highlighted $65 allowance on page 2. No sign-in is required. The first request may take a few seconds while the models start.

The public demo accepts three files at a time, with up to 64 indexed passages per file. Text PDFs can be up to 3 MiB. Scanned PDFs and images can be up to 10 MiB. Refreshing clears your uploads and chats. Use non-sensitive files only.

### Read a scan or a photo

1. Select **Upload PDF or image** or drop a PDF, PNG, JPEG, WebP, BMP or AVIF onto the workspace. The browser checks each PDF page for selectable text and runs English OCR on scans. You can cancel while it reads.
2. Ask for one detail, such as “What is the amount due?” An image counts as page 1. Mixed PDFs keep their original page numbers, including blank pages.
3. Open the file citation to see the highlighted answer. On OCR pages, expand **View original scan** to compare it with the page in your browser. [See a scanned invoice citation](docs/ocr-citation.png).

[PDF.js](https://github.com/mozilla/pdf.js) renders pages and [Tesseract.js](https://github.com/naptha/tesseract.js) reads printed text. AskFolio serves the workers, WebAssembly and English language data itself. No paid OCR API or account is needed. The first scan loads these assets on demand.

The browser sends recognized text, page numbers and the filename to the server for indexing. For regular PDFs it sends the PDF itself. Each question includes the selected indexes in the demo. Original scan previews are available only in the tab where you opened the file. For private documents, run AskFolio locally with external generation disabled.

### What to ask

- Ask “What is the daily meal allowance for travel?” to get **$65 per person** with a page citation.
- Try the exact label on a form, such as “What is the invoice number?” or “What is the lantern code?” The labels come from the uploaded text. If several documents have different values for the same field, select one file.
- Ask one factual question at a time. The reader works best on clear, upright English text. It can miss information or select the wrong phrase, especially with merged columns or questions that require combining facts. OCR can misread handwriting, blurry text and similar-looking digits. Check important values against the original.

## Run with Docker

```sh
git clone https://github.com/pankuprudhviraju1/AskFolio.git
cd AskFolio
docker compose up --build
```

Open [AskFolio](http://127.0.0.1:8000) or [the interactive API](http://127.0.0.1:8000/docs). The first build downloads dependencies and about 180 MB of checksum-verified model files. The container runs as a non-root user and keeps the SQLite library in a named volume.

A new library includes a [fictional studio handbook](examples/Fieldwork%20Handbook.pdf). Ask **“What is the daily meal allowance for travel?”** and open the citation to check the $65 allowance on page 2. Ask **“Does Fieldwork offer pet insurance?”** to see an abstention. Upload your own document or explore [more examples](examples/README.md).

## Three stages in one repository

| Version | What changed |
| --- | --- |
| [v1](https://github.com/pankuprudhviraju1/AskFolio/tree/v1) | Page-aware PDF extraction, overlapping chunks, MiniLM embeddings, cosine search and a local extractive reader with citations |
| [v2](https://github.com/pankuprudhviraju1/AskFolio/tree/v2) | BM25, weighted reciprocal rank fusion, cross-encoder reranking and an endpoint for comparing retrieval methods |
| [v3](https://github.com/pankuprudhviraju1/AskFolio/tree/v3) | Evaluation, bounded PDF parsing, authenticated API option, streaming, caching, feedback, metrics, optional generative answers, React and Docker |

Use `git switch --detach v1` or `git switch --detach v2` to try the earlier APIs with their own instructions. Return with `git switch main`. Use a fresh library for each version.

## What reranking changed

On a development set of 60 questions and 90 passages, the correct passage appeared in the first five results **59 times with reranking** and 57 times with vector search. Reranking added about 45 ms to p95 retrieval time on the test Mac.

| Method | Hits | Recall@5 | MRR@5 | Retrieval p95 |
| --- | ---: | ---: | ---: | ---: |
| Vector | 57/60 | 95.00% | 0.7192 | 1.449 ms |
| Hybrid | 56/60 | 93.33% | 0.6203 | 1.457 ms |
| Hybrid + rerank | 59/60 | 98.33% | 0.7325 | 46.575 ms |

BM25 helped with identifiers like `LAB-0081` but sometimes displaced paraphrases. Reserving three vector matches in the reranking pool helped retain those passages. These synthetic examples guided tuning. They measure regression on this collection and do not establish accuracy on new PDFs. The separate end-to-end check passed seven questions with expected answers and page citations plus three questions requiring abstention.

[Method and trade-offs](evaluation/README.md) · [Labeled examples](evaluation/corpus.tsv) · [Per-query ranks and PDF checks](evaluation/results.json)

## How AskFolio answers a question

1. **Index.** A separate Python process extracts selectable text with pypdf. For scans, the browser submits one text string per physical page. Both paths retain the original page numbers. Split each page into 224 WordPiece tokens with 40 tokens of overlap. MiniLM produces normalized 384-dimensional embeddings. SQLite stores filenames, extracted passages and vectors. Matching file contents reuse the original record.
2. **Retrieve.** Search all documents or one file. Vector search uses exact cosine similarity. Hybrid search merges up to 50 vector and 50 BM25 candidates. Each list contributes its weight divided by `60 + rank` with ranks starting at one. The default keyword weight is 0.5.
3. **Rerank.** Keep the best three semantic candidates, fill the remaining slots from the fused ranking, and score up to 20 question-passage pairs with an MS MARCO cross-encoder. Return five by default.
4. **Answer.** For direct questions about a labeled value, AskFolio checks the selected documents for a unique match before ranking. Conflicting values cause it to abstain. For prose, a SQuAD2 reader looks at passages with cosine similarity of at least 0.24 or a positive reranker logit. It quotes the answer phrase with its units when supported. For a short personal question on one small document, the reader can also check an unlabeled line when two phrasings agree on the same value and location. Open the citation to check the file, page and highlighted quote.
5. **Observe.** A request trace records timings, retrieval mode, cache state and model usage. Analytics separates live process metrics from the saved benchmark. The answer cache holds 128 entries for five minutes. A separate cache holds 256 query embeddings. Document changes invalidate cached results. Exact field answers and demo uploads bypass the answer cache.

## Run from source

Use Python 3.13 on macOS or Linux, and Node.js 22.18+ with npm. From the repository root run the following commands.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m rag.download
npm ci --prefix web
npm run build --prefix web
python -m uvicorn rag.api:app --host 127.0.0.1 --port 8000
```

For frontend development, run `npm run dev --prefix web` in a second terminal. Vite proxies API requests to port 8000.

### Verify changes

```sh
python -m pytest -q
python -m evaluation.run --check --output /tmp/folio-results.json
cd web
npx playwright install chromium
npm test
```

The evaluation runs against a temporary database with remote generation disabled. Omit `--output` to update the report shown in Analytics. Browser tests use a separate database and start an API on port 8163.

## API

```sh
base=http://127.0.0.1:8000
curl "$base/api/documents" -F 'file=@examples/Fieldwork Handbook.pdf'
curl "$base/api/ask" -H 'Content-Type: application/json' \
  -d '{"question":"What is the daily meal allowance for travel?","mode":"rerank","k":5}'
curl -N "$base/api/ask/stream" -H 'Content-Type: application/json' \
  -d '{"question":"How many paid vacation days do I get?"}'
```

| Path | Behavior |
| --- | --- |
| `GET /health` | Check that the service started and can read its database |
| `GET /api/documents`, `POST /api/documents` | List documents or upload a text PDF as multipart `file` |
| `POST /api/documents/ocr` | Index OCR results as JSON. Send `filename`, an array of `pages` in physical order and one-based `ocr_pages`. Use an empty string for a blank page. |
| `DELETE /api/documents/{id}` | Remove a document and its indexed passages |
| `POST /api/search` | Compare `vector`, `hybrid` and `rerank` results. The `score` field is cosine similarity in every mode. |
| `POST /api/ask`, `POST /api/ask/stream` | Return a cited answer as JSON or server-sent events. The stream sends status immediately, then verified answer text in deltas and a final result or error. |
| `POST /api/feedback` | Send the answer trace `id` and a boolean `helpful` |
| `GET /api/metrics` | Inspect latency, estimated model API cost, cache hits, abstentions, errors, feedback and evaluation results |

For a direct API client, run recognition before calling the OCR endpoint. The UI handles this step automatically. This example indexes a previously recognized image.

```sh
curl "$base/api/documents/ocr" -H 'Content-Type: application/json' \
  -d '{"filename":"receipt.jpg","pages":["Amount due: $480.00\nAmount paid: $225.00"],"ocr_pages":[1]}'
```

Search and ask accept `question`, optional `document_id`, `mode`, `k` from 1 to 10 and `keyword_weight` strictly between 0 and 1. Questions are independent. Chat history stays in browser memory until reload.

## Configuration and deployment boundaries

The live demo uses [the Vercel entrypoint](app.py) with a read-only sample library. The deployment build downloads the pinned models, builds the React UI and losslessly compresses the models and browser OCR loaders. The Docker and native configurations below use a persistent local library.

See [the environment example](.env.example). Docker Compose reads `.env`. For native runs export variables before starting the API.

- **Single shared library.** Run one API worker. Compose binds to loopback. Everyone with access can read and delete all indexed documents. Before exposing it beyond localhost, set `RAG_API_KEY`, restrict `RAG_ALLOWED_HOSTS`, and use a trusted HTTPS reverse proxy with request limits. The UI accepts the key in memory. API clients send `X-API-Key`. Multi-tenant access control and distributed caches are outside this demo.
- **Local data.** The app retains extracted text and embeddings in `.data/` and discards the original file after ingestion. Protect the volume accordingly. Set `RAG_SEED_DEMO=0` before first startup to skip the example. Process-local metrics and feedback cover the last 500 completed questions and reset on restart.
- **Limits.** The local UI accepts PDFs and images up to 10 MiB, 100 pages and 600 chunks per file. Text is limited to 30,000 characters per page and 400,000 per document. The library accepts 10,000 chunks. The parser has a 10-second timeout. API limits default to 60 requests per minute per client address, three simultaneous model jobs and one upload. POST requests require Content-Length.
- **Optional synthesis.** Set both `RAG_LLM_URL` (the full chat-completions URL) and `RAG_LLM_MODEL` for an OpenAI-compatible JSON endpoint. Set `RAG_LLM_KEY` if required. This sends the question and eligible source text to that endpoint. The server checks each returned quote against its passage and falls back to the local reader on invalid output or service failure. A matching quote cannot guarantee that every generated claim is correct. Review the cited page.
- **Cost.** Set `RAG_INPUT_USD_PER_M` and `RAG_OUTPUT_USD_PER_M` to the provider rates per million tokens. Unknown cost displays as a dash. Local answers incur zero model API charges. The estimate excludes compute and hosting.

## Model credits

The [download script](rag/download.py) fetches pinned ONNX revisions and verifies their SHA-256 digests. Weights are excluded from Git. Embeddings use [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Reranking uses [MS MARCO MiniLM L6 v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2). The local reader uses [deepset MiniLM SQuAD2](https://huggingface.co/deepset/minilm-uncased-squad2) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) via [lquint’s ONNX conversion](https://huggingface.co/lquint/minilm-uncased-squad2-onnx). This repository uses those weights unchanged.

---

[AskFolio on GitHub](https://github.com/pankuprudhviraju1/AskFolio) · [Prudhvi Raju Panku](https://github.com/pankuprudhviraju1) · [LinkedIn](https://www.linkedin.com/in/p-prudhvi-raju/)
