# Customer Service AI

Small RAG pipeline for drafting grounded support-ticket replies from local help-center content.

The default mode is a structured mock LLM so the repository runs without secrets. When dependencies are installed and `OPENAI_API_KEY` is set, the same pipeline can use OpenAI structured generation.

## Run

```bash
uv run python main.py
```

This reads `tickets.json` and `kb_articles.json`, then writes:

- `results.json`
- `debug_report.json`

## Validate

```bash
uv run python validate.py
```

The validator checks that all required files exist, JSON is valid, every input ticket has one output, the required schema is respected, article IDs are valid, T1 retrieves the deposit article, T4 safely refuses trading advice, and repeated runs are reproducible.

## Model Mode

Default auto mode:

```bash
uv run python main.py
```

Force mock mode:

```bash
SERVICE_MODEL_MODE=mock uv run python main.py
```

Force OpenAI mode:

```bash
SERVICE_MODEL_MODE=openai uv run python main.py
```

Optional model override in `.env`:

```bash
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4.1-mini
```

OpenAI credentials are read from `.env` in the repository root, not from the system environment. The `SERVICE_MODEL_MODE` shell variable still controls whether the app runs in `mock`, `auto`, or `openai` mode. `.env` is ignored by git.

## Pipeline

The implementation follows these stages:

```text
LOAD_DATA -> INDEX_KB -> CLASSIFY_INTENT -> RETRIEVE_CONTEXT -> GENERATE_REPLY -> VALIDATE_OUTPUT -> WRITE_RESULTS
```

The service keeps retrieval and model calls separate:

- BM25-style lexical retrieval over local KB articles
- a small LLM classifier boundary with constrained intent labels
- a structured reply-generation boundary with schema validation
- OpenAI `responses.parse` + Pydantic when OpenAI mode is enabled
- a deterministic mock LLM fallback for local validation without an API key
- output validation and safety checks before results are written

Retrieval, classification, generation, and validation are separate modules, so the mock LLM, OpenAI adapter, or retrieval strategy can be swapped independently.

## Code Layout

```text
customer_service_ai/
  pipeline.py              # Orchestrates the end-to-end ticket flow
  io.py                    # JSON file loading/writing helpers
  llm/
    support_llm.py         # Mock and OpenAI structured-output LLM clients
  rag/
    prompts.py             # System, classifier, and reply prompts
    retrieval.py           # Deterministic BM25-style local KB retrieval
  validation/
    schemas.py             # Pydantic data models and safety validation

main.py                    # Evaluator entrypoint: run the pipeline
validate.py                # Evaluator entrypoint: validate generated artifacts
tests/                     # Unit tests for layout, schemas, and mock mode
```
