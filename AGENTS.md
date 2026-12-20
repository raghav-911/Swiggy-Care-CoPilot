# Development rules

- Treat `PROJECT_BRIEF.md` as the authoritative specification. Read it fully before implementing project components; do not modify it.
- Work one stage at a time and stop for user approval before starting the next stage.
- Preserve existing work. Inspect files and dependencies before changing them; do not delete work without approval.
- Use modular, importable Python in `src/`, reliable repository-relative paths, meaningful names, and docstrings for important functions.
- Never fabricate metrics or report outputs. Generate reports from actual code output.
- Use synthetic data only. Run the supplied generator exactly as provided; do not alter it or manually edit `data/raw/`. Put transformed data in `data/processed/`.
- No paid APIs, API keys, cloud accounts, or deployment. Embeddings run locally. Use deterministic `mock_llm`; all money values use INR.
- Use CPU-compatible dependencies and pin compatible versions progressively in `requirements.txt`.
- Use `random_state=42` wherever required. Do not tune on test data except where the brief allows it.
- Keep all final work on `main`; do not push without user approval. Build meaningful commits, including explicit Part A through Part F messages.
- Do not begin the next stage until the current stage is complete, explained, verified, and approved.
