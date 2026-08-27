# RAG-TaxBot

Citation-first RAG assistant for questions about Russian taxes. The project uses only official FNS pages as the source of truth and is designed to fail safely when the retrieved context is insufficient.

> This is an educational engineering project, not legal or tax advice. Always verify a decision against the current information on [nalog.gov.ru](https://www.nalog.gov.ru/).

## What changed in v0.2

- Removed hardcoded answers from the main answer path.
- Replaced the original monolithic notebook flow with importable modules for crawling, chunking, retrieval, answering and evaluation.
- Added exact FNS host allow-listing, URL normalization, request timeouts and retry policy.
- Added source metadata to every chunk and citation IDs to every answer.
- Added a deterministic TF-IDF retriever that works without a GPU or an LLM, plus optional semantic reranking with `sentence-transformers`.
- Added an extractive safe mode that returns evidence snippets instead of inventing an answer.
- Added repeatable unit tests and a small evaluation dataset. Metrics are computed from labelled terms and source presence, not from whether an answer contains a particular word.

The original notebook is preserved at `legacy/RAG_Tax_Consultant_legacy.ipynb` as a legacy demonstration. It is not the recommended entry point for new runs.

## Architecture

```text
FNS pages -> allow-listed crawler -> clean text -> overlap-aware chunks
                                      |
                                      v
                              JSONL document store
                                      |
                                      v
                       lexical retrieval (+ optional LLM)
                                      |
                                      v
                     answer + source URLs, or safe refusal
```

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -e .
```

Fetch and chunk a bounded set of official FNS pages:

```bash
rag-taxbot crawl --max-pages 20 --max-depth 1
```

Ask a question in dependency-light extractive mode:

```bash
rag-taxbot ask "Какой вычет предоставляется на второго ребёнка?"
```

For local generation, install the optional dependencies and provide a local GGUF model path:

```bash
python -m pip install -e ".[llm]"
rag-taxbot ask "Какие ставки НДФЛ применяются к зарплате?" --model models/qwen2.5-1.5b-instruct-q4_k_m.gguf
```

To blend TF-IDF with semantic retrieval, add `--embedding-model intfloat/multilingual-e5-large`.

No API key is required by the default path. The crawler stores generated data under `data/`, which is intentionally ignored by Git because FNS pages and model files should be refreshed rather than committed.

## Tests and evaluation

```bash
python -m pip install -e ".[dev]"
pytest -q
```

`eval/questions.jsonl` is a starting point, not a claim of production accuracy. A serious evaluation should expand it to a versioned set of questions with expected facts, source URLs, refusal cases and latency measurements.

## Repository layout

```text
src/rag_taxbot/
  ingest.py       # FNS crawling, cleaning, chunking and JSONL persistence
  retrieval.py    # lexical retrieval + optional semantic reranking
  answer.py       # citation-aware prompts and safe extractive mode
  evaluate.py     # labelled evaluation helpers
  cli.py          # crawl/ask command-line interface
tests/             # unit tests for the safety-critical contracts
eval/              # versioned evaluation questions
legacy/RAG_Tax_Consultant_legacy.ipynb  # original notebook, preserved for reference
```

## Roadmap

1. Add a persisted semantic index with a versioned embedding model.
2. Add reranking and retrieval metrics such as Recall@k and MRR.
3. Add source-date filtering and automatic refresh jobs for changed FNS pages.
4. Add a small FastAPI/Gradio demo and CI checks for linting, tests and dependency vulnerabilities.
