# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is a local, synthetic-data project that joins order analytics, refund-risk prediction, customer-ticket triage, policy retrieval, and an agent with tools and session memory. A FastAPI application exposes the integrated functions locally. It uses INR, CPU-compatible packages, and a deterministic local `mock_llm`; it makes no paid API calls and requires no cloud service.

## Setup

Use Python 3.14 and PowerShell from the repository root:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Calling the virtual environment's Python directly avoids changing PowerShell's script-execution policy. The first embedding-model run needs the local `all-MiniLM-L6-v2` files already present under `models/embeddings/`. No runtime API key is required. The repository stores generated synthetic data and model artifacts; the embedding model is also stored locally.

## How to reproduce

Run the project stages in order from the repository root:

```powershell
.\.venv\Scripts\python.exe src/generate_data.py
.\.venv\Scripts\python.exe -m src.data
.\.venv\Scripts\python.exe -m src.features
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.text
.\.venv\Scripts\python.exe -m src.rag
.\.venv\Scripts\python.exe src/agent.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

The API provides `GET /health` and `POST /predict-risk`, `POST /triage`, `POST /ask`, and `POST /tickets`. FastAPI publishes the interactive local schema at `/docs`. A compact integration and performance log is in [docs/api_log.md](docs/api_log.md). For API details and current project evidence, see the stage reports in `docs/`.

For the local demo, start Uvicorn and open the root page at `127.0.0.1:8000` in a browser. The page includes a session-aware care chat with example policy/order questions and a ticket form. Submitting the ticket form classifies the issue and writes an open ticket record to `data/processed/raised_tickets.jsonl`; the ticket ID and category appear on screen. This is a local synthetic demonstration, not a connection to Swiggy's support systems.

## Repository layout

```text
app.py                 FastAPI application
web/index.html         Swiggy-inspired local chat and ticket demo
src/                   Data, feature, ML, RAG, tool, memory, and agent modules
data/raw/              Deterministically generated synthetic source data and policies
data/processed/        Clean data, features, embeddings, and prediction output
models/                Saved risk, segment, and ticket model artifacts
prompts/               Static RAG system prompt
docs/                  Audit, model, RAG, agent, and API reports
tests/                 Part A–F automated checks
```

## Versions used

The project virtual environment uses Python 3.14.7. Direct dependencies are pinned in `requirements.txt`: NumPy 2.3.5, pandas 3.1.2, scikit-learn 1.10.0, XGBoost 3.4.1, PyTorch 2.14.1 CPU, sentence-transformers 6.3.0, NLTK 3.9.2, FastAPI 0.168.3, Uvicorn 0.58.0, and HTTPX 0.28.1. The embedding model is `all-MiniLM-L6-v2` (384 dimensions).

## Results summary

| Part | Result |
|---|---|
| A | 4,080 raw rows (80 exact duplicates), 4,000 unique cleaned orders, 1,048 customers, and 427 refund requests; see [data audit](docs/data_audit.md). |
| B | XGBoost tuned champion: training-only 5-fold ROC AUC 0.7743 ± 0.0312; test ROC AUC 0.7942 and F1 0.3168 at threshold 0.5. The selected test-cost threshold is 0.2; test-label selection leakage is disclosed; see [modelling report](docs/modelling_report.md). |
| C | Test macro-F1: TF-IDF + Logistic Regression 0.9266; MiniLM MLP 0.9665; see [text report](docs/text_report.md). |
| D | Section retrieval Hit@1 10/12 (83.3%) and Hit@3 11/12 (91.7%); see [RAG report](docs/rag_report.md). |
| E | Eight authored scenarios passed, including compensation boundaries and memory checks; see [agent report](docs/agent_report.md). |
| F | API request validation and batch probability/flag agreement checks are recorded in the [API log](docs/api_log.md). |

These results describe synthetic project fixtures and do not estimate production performance.

## Model card

### Intended use

Demonstrate a local support workflow: route synthetic tickets, score refund risk for cleaned synthetic orders, retrieve handbook passages, calculate delay compensation, and answer through a session-aware API. The risk score is a review signal, not an automatic refund decision.

### Data and models

All examples are generated synthetic data, not actual Swiggy customer records. The risk model is tuned XGBoost (`model_v2.pkl`); the ticket router is TF-IDF with Logistic Regression (`ticket_tfidf_v1.pkl`). The embedding model is used locally for policy and conversation retrieval. Reported results and split details are in the Part B–D reports.

### Metrics and fairness

XGBoost training-only five-fold ROC AUC is 0.7743 ± 0.0312; held-out test ROC AUC is 0.7942. Ticket macro-F1 is 0.9266 for TF-IDF + Logistic Regression and 0.9665 for MiniLM MLP. At the required threshold, Metro and Tier-2 synthetic test slices have recall 0.4478 and 0.5000, respectively, and predicted-risk shares 0.1057 and 0.1867. The predicted-risk-share gap is 0.0811. These small synthetic slices cannot establish real-world fairness. The test-selected threshold is subject to leakage and must be reselected on separate validation data before any operational use.

### Limitations and oversight

Synthetic patterns may not represent real orders, customers, policies, or language. Ticket phrases can be ambiguous, and the deterministic answer function is not a general-purpose language model. Unseen category values and changes in upstream schemas require review. A human support agent must verify order evidence and policy applicability before taking a consequential action; the model must not issue refunds autonomously.

## Monitoring and retraining

For a future, authorized deployment, record these signals and investigate when a trigger is crossed:

1. **Input quality:** investigate and pause automated scoring if more than 1% of a daily batch has missing required fields, invalid dates, or out-of-range values.
2. **Feature drift:** review retraining when a population stability index exceeds 0.20 for a core risk feature over two consecutive weekly windows.
3. **Labeled performance:** retrain and revalidate if rolling 30-day ROC AUC drops below 0.68 or falls by more than 0.05 from the validated baseline.
4. **Group outcomes:** trigger a fairness review when Metro/Tier-2 recall or predicted-risk-share absolute gap exceeds 0.10 on at least 100 labeled examples per group.
5. **Policy freshness:** rebuild policy embeddings and rerun all in-scope and out-of-scope checks whenever handbook text or policy IDs change.

These are proposed operational triggers, not observed monitoring results. Retraining requires fresh, representative, authorized labels, a new evaluation, and human review.

## Versioning

Git tracks source code, tests, configuration, reports, and small reproducibility metadata. Git commits should identify meaningful stage changes; keep the final branch on `main` and do not push without approval. DVC-style versioning can track large datasets and model binaries by content hash while storing metadata and remote locations separately. This repository currently keeps its synthetic fixtures and model files locally; it does not configure a DVC remote or cloud storage.

## Responsible AI checklist

| Item | Status | Evidence or reason |
|---|---|---|
| Data representativeness | Not met | Data are synthetic; see `PROJECT_BRIEF.md` and the Part A reports. |
| Missing data and outliers handled | Met | Median imputations and retained IQR outliers are documented in `docs/data_audit.md`. |
| Bias evaluated on all groups | Not met | Metro/Tier-2 slices are reported in `docs/modelling_report.md`, but all groups are not evaluated. |
| Stability under cross-validation | Met | Five-fold training CV mean and standard deviation are in `docs/modelling_report.md`. |
| Explainability | Met | Feature importance, permutation importance, and threshold trade-offs are reported in `docs/modelling_report.md`; explanations are not causal. |
| Privacy | Met | Only synthetic data are used; no secrets or real customer records are needed. |
| Human oversight for high-risk decisions | Met | The model card requires human verification and prohibits autonomous refund decisions. |
| Continuous monitoring | Not met | Concrete triggers are proposed above, but no production stream is monitored. |
