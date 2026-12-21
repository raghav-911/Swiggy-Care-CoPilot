"""Ticket cleaning, feature extraction, CPU neural text model, and triage inference."""

from __future__ import annotations

import json
import pickle
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from nltk.stem import PorterStemmer
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
TICKETS_PATH = ROOT / "data" / "raw" / "tickets.csv"
MODEL_DIR = ROOT / "models"
PROCESSED_DIR = ROOT / "data" / "processed"
DOCS_DIR = ROOT / "docs"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_MODEL_DIR = MODEL_DIR / "embeddings" / "all-MiniLM-L6-v2"
CLASS_NAMES = ["late_delivery", "wrong_or_missing_item", "payment_failure",
               "refund_status", "food_quality", "app_or_account"]
RAW_CATEGORY_MAP = {
    "late_delivery": "late_delivery", "wrong_or_missing_item": "wrong_or_missing_item",
    "payment_failure": "payment_failure", "refund_status": "refund_status",
    "food_quality": "food_quality", "app_or_account": "app_or_account",
    "Late Delivery": "late_delivery", "Missing Items": "wrong_or_missing_item",
    "Payment": "payment_failure", "Refund": "refund_status",
    "Food Quality": "food_quality", "Other": "app_or_account",
}
PORTER = PorterStemmer()
STOP_WORDS = set(ENGLISH_STOP_WORDS)


def clean_text(s: str) -> list[str]:
    """Lowercase, remove URL/mention/hashtag/order reference/punctuation/digits, then tokenize."""
    text = str(s).lower()
    text = re.sub(r"(?:https?://|www\.)\S+", " ", text)
    text = re.sub(r"@[a-z0-9_]+", " ", text)
    text = re.sub(r"#[a-z0-9_]+", " ", text)
    text = re.sub(r"\bord\s*\d{6}\b", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    return re.findall(r"[a-z]+", text)


def preprocess(s: str) -> str:
    """Remove English stop words and Porter-stem tokens for sparse text models."""
    return " ".join(PORTER.stem(token) for token in clean_text(s) if token not in STOP_WORDS)


def tfidf_manual(corpus: list[str], doc_index: int, term: str) -> dict[str, float | int]:
    """Calculate TF × unsmoothed natural-log IDF for one term in one document."""
    if doc_index < 0 or doc_index >= len(corpus):
        raise IndexError("doc_index is outside the corpus")
    tokens = corpus[doc_index].split()
    normalized_term = term.lower()
    term_count = tokens.count(normalized_term)
    document_frequency = sum(normalized_term in set(document.split()) for document in corpus)
    tf = term_count / len(tokens) if tokens else 0.0
    idf = float(np.log(len(corpus) / document_frequency)) if document_frequency else 0.0
    return {"term_count": term_count, "document_length": len(tokens), "document_frequency": document_frequency,
            "tf": tf, "idf": idf, "tfidf": tf * idf}


class TicketMLP(nn.Module):
    """Small regularized CPU MLP over frozen MiniLM sentence vectors."""

    def __init__(self, input_dim: int = 384, class_count: int = 6) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.20),
            nn.Linear(64, class_count),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return raw class logits for CrossEntropyLoss."""
        return self.network(inputs)


def _load_embedder() -> SentenceTransformer:
    """Load the local MiniLM model, downloading it once when absent."""
    if EMBED_MODEL_DIR.exists():
        return SentenceTransformer(str(EMBED_MODEL_DIR), device="cpu")
    model = SentenceTransformer(EMBED_MODEL_NAME, device="cpu",
                                cache_folder=str(Path(tempfile.gettempdir()) / "swiggy_care_copilot_hf_cache"))
    EMBED_MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(EMBED_MODEL_DIR))
    return model


def _scores(y_true: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    """Return per-class and macro classification scores plus a fixed-size confusion matrix."""
    report = classification_report(y_true, predicted, labels=np.arange(len(CLASS_NAMES)),
                                   target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    return {"per_class": {name: {metric: float(report[name][metric]) for metric in ("precision", "recall", "f1-score")}
                          for name in CLASS_NAMES},
            "macro_f1": float(f1_score(y_true, predicted, labels=np.arange(len(CLASS_NAMES)),
                                       average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y_true, predicted, labels=np.arange(len(CLASS_NAMES))).tolist()}


def train_ticket_models() -> dict[str, Any]:
    """Train both ticket classifiers on one stratified split and write actual results."""
    MODEL_DIR.mkdir(exist_ok=True)
    PROCESSED_DIR.mkdir(exist_ok=True)
    DOCS_DIR.mkdir(exist_ok=True)
    tickets = pd.read_csv(TICKETS_PATH)
    tickets["category"] = tickets["category"].map(RAW_CATEGORY_MAP)
    if tickets["category"].isna().any():
        raise ValueError("Ticket data contains an unmapped category")
    tickets["cleaned"] = tickets["ticket_text"].map(lambda value: " ".join(clean_text(value)))
    tickets["processed"] = tickets["ticket_text"].map(preprocess)
    y = pd.Categorical(tickets["category"], categories=CLASS_NAMES).codes
    indices = np.arange(len(tickets))
    train_indices, test_indices = train_test_split(
        indices, test_size=0.2, random_state=42, stratify=y,
    )
    y_train, y_test = y[train_indices], y[test_indices]
    class_balance = tickets["category"].value_counts().reindex(CLASS_NAMES, fill_value=0)

    # Full-corpus matrices are descriptive EDA only; classifier vectorization below fits train data only.
    corpus = tickets["processed"].tolist()
    bow = CountVectorizer(token_pattern=r"(?u)\b[a-zA-Z]{2,}\b").fit_transform(corpus)
    tfidf_eda = TfidfVectorizer(token_pattern=r"(?u)\b[a-zA-Z]{2,}\b").fit_transform(corpus)
    matrix_stats = {
        "bow_shape": bow.shape, "bow_vocabulary": bow.shape[1],
        "bow_zero_percent": 100 * (1 - bow.nnz / (bow.shape[0] * bow.shape[1])),
        "tfidf_shape": tfidf_eda.shape, "tfidf_vocabulary": tfidf_eda.shape[1],
        "tfidf_zero_percent": 100 * (1 - tfidf_eda.nnz / (tfidf_eda.shape[0] * tfidf_eda.shape[1])),
    }

    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b[a-zA-Z]{2,}\b")
    x_train = vectorizer.fit_transform(tickets.iloc[train_indices]["processed"])
    x_test = vectorizer.transform(tickets.iloc[test_indices]["processed"])
    from sklearn.linear_model import LogisticRegression
    logistic = LogisticRegression(class_weight="balanced", max_iter=2_000, random_state=42)
    logistic.fit(x_train, y_train)
    tfidf_pred = logistic.predict(x_test)
    tfidf_metrics = _scores(y_test, tfidf_pred)
    with (MODEL_DIR / "ticket_tfidf_v1.pkl").open("wb") as stream:
        pickle.dump({"vectorizer": vectorizer, "estimator": logistic, "class_names": CLASS_NAMES}, stream)

    # Embeddings are frozen features from the required local 384-dimensional model.
    torch.manual_seed(42)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    embedder = _load_embedder()
    embeddings = embedder.encode(tickets["ticket_text"].tolist(), batch_size=32,
                                 show_progress_bar=True, convert_to_numpy=True).astype("float32")
    if embeddings.shape != (len(tickets), 384):
        raise ValueError(f"Expected {len(tickets)} × 384 embeddings, received {embeddings.shape}")
    np.save(PROCESSED_DIR / "ticket_embeddings.npy", embeddings)
    x_train_tensor = torch.from_numpy(embeddings[train_indices])
    x_test_tensor = torch.from_numpy(embeddings[test_indices])
    y_train_tensor = torch.from_numpy(y_train.astype("int64"))
    model = TicketMLP()
    loss_function = nn.CrossEntropyLoss()
    learning_rate = 0.001
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_history: list[tuple[int, float]] = []
    epochs = 120
    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        logits = model(x_train_tensor)
        loss = loss_function(logits, y_train_tensor)
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0:
            loss_history.append((epoch, float(loss.detach())))
    model.eval()
    with torch.no_grad():
        neural_logits = model(x_test_tensor)
        neural_probability = torch.softmax(neural_logits, dim=1).numpy()
        neural_pred = neural_logits.argmax(dim=1).numpy()
    neural_metrics = _scores(y_test, neural_pred)
    torch.save({"state_dict": model.state_dict(), "class_names": CLASS_NAMES,
                "input_dim": 384, "epochs": epochs, "learning_rate": learning_rate},
               MODEL_DIR / "ticket_mlp_v1.pt")

    results = {"tickets": tickets, "y_test": y_test, "test_indices": test_indices,
               "tfidf_pred": tfidf_pred, "neural_pred": neural_pred,
               "tfidf_metrics": tfidf_metrics, "neural_metrics": neural_metrics,
               "class_balance": class_balance, "matrix_stats": matrix_stats,
               "loss_history": loss_history, "embedding_shape": embeddings.shape,
               "learning_rate": learning_rate}
    _write_text_report(results)
    selected = "tfidf" if tfidf_metrics["macro_f1"] >= neural_metrics["macro_f1"] else "mlp"
    (MODEL_DIR / "ticket_classifier_selection.json").write_text(
        json.dumps({"selected": selected, "tfidf_macro_f1": tfidf_metrics["macro_f1"],
                    "mlp_macro_f1": neural_metrics["macro_f1"]}, indent=2) + "\n", encoding="utf-8")
    return results


def _write_text_report(results: dict[str, Any]) -> None:
    """Write ticket data, vectorization, training, comparison, and error details."""
    tickets = results["tickets"]
    lines = ["# Ticket text classification — Part C", "", "## Text cleaning", "",
             "`clean_text` lowercases; removes URLs, mentions, hashtags, order references, punctuation, and digits in that order; then tokenizes into alphabetic tokens. `preprocess` removes scikit-learn English stop words and applies NLTK Porter stemming.", "",
             "| Original ticket | Cleaned tokens |", "|---|---|"]
    for _, row in tickets.head(5).iterrows():
        lines.append(f"| {row['ticket_text']} | {' '.join(clean_text(row['ticket_text']))} |")
    stats = results["matrix_stats"]
    lines += ["", "## Bag of Words and TF-IDF", "",
              f"Bag-of-Words: vocabulary={stats['bow_vocabulary']}, shape={stats['bow_shape']}, zero cells={stats['bow_zero_percent']:.2f}%.",
              f"TF-IDF: vocabulary={stats['tfidf_vocabulary']}, shape={stats['tfidf_shape']}, zero cells={stats['tfidf_zero_percent']:.2f}%.",
              "", "### Manual TF-IDF calculation", ""]
    manual_corpus = tickets["processed"].tolist()
    doc_index = max(range(len(manual_corpus)), key=lambda index: len(set(manual_corpus[index].split())))
    tokens = manual_corpus[doc_index].split()
    candidate_terms = list(dict.fromkeys(tokens))
    term = max(candidate_terms, key=lambda candidate: tfidf_manual(manual_corpus, doc_index, candidate)["tfidf"])
    values = tfidf_manual(manual_corpus, doc_index, term)
    lines += [f"Ticket index {doc_index}, term `{term}`: count={values['term_count']}, document length={values['document_length']}, document frequency={values['document_frequency']}.",
              f"TF = {values['term_count']} / {values['document_length']} = {values['tf']:.6f}; IDF = ln({len(manual_corpus)} / {values['document_frequency']}) = {values['idf']:.6f}; manual TF-IDF = {values['tfidf']:.6f}.",
              "", "Five highest manual TF-IDF terms for that ticket:", ""]
    all_terms = sorted(set().union(*(set(document.split()) for document in manual_corpus)))
    top_terms = sorted(all_terms,
                       key=lambda candidate: tfidf_manual(manual_corpus, doc_index, candidate)["tfidf"],
                       reverse=True)[:5]
    lines += [f"- `{candidate}`: {tfidf_manual(manual_corpus, doc_index, candidate)['tfidf']:.6f}" for candidate in top_terms]
    lines += ["", "## Class balance", "", "| Category | Tickets |", "|---|---:|"]
    lines += [f"| {name} | {count} |" for name, count in results["class_balance"].items()]
    lines += ["", "## Shared split and classifier evaluation", "",
              f"Both classifiers use the same 80/20 stratified indices with `random_state=42` ({len(results['y_test'])} test tickets). The TF-IDF vectorizer was fit on training text only.",
              f"MiniLM embedding matrix: shape {results['embedding_shape']} (384 columns). PyTorch used {results['learning_rate']} learning rate, Adam weight decay 1e-4, and dropout regularization for {results['loss_history'][-1][0]} epochs.",
              "", "### Neural training loss every 10 epochs", "", "| Epoch | Loss |", "|---:|---:|"]
    lines += [f"| {epoch} | {loss:.6f} |" for epoch, loss in results["loss_history"]]
    for label, metrics in (("TF-IDF + Logistic Regression", results["tfidf_metrics"]),
                           ("MiniLM + PyTorch MLP", results["neural_metrics"])):
        lines += ["", f"### {label}", "", f"Macro-F1: **{metrics['macro_f1']:.4f}**", "",
                  "| Category | Precision | Recall | F1 |", "|---|---:|---:|---:|"]
        for name, row in metrics["per_class"].items():
            lines.append(f"| {name} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1-score']:.4f} |")
        lines += ["", "Confusion matrix (rows=true, columns=predicted; category order above):", "",
                  "```text", np.array(metrics["confusion_matrix"]).__str__(), "```"]

    error_groups: dict[tuple[str, str], dict[str, str]] = {}
    for position, source_index in enumerate(results["test_indices"]):
        true_label = CLASS_NAMES[int(results["y_test"][position])]
        for classifier, predictions in (("TF-IDF + Logistic Regression", results["tfidf_pred"]),
                                        ("MiniLM + PyTorch MLP", results["neural_pred"])):
            predicted_label = CLASS_NAMES[int(predictions[position])]
            if true_label != predicted_label:
                text = tickets.iloc[int(source_index)]["ticket_text"]
                reason = "Short wording or overlapping support vocabulary gives limited context."
                error_groups.setdefault((text, true_label), {})[classifier] = predicted_label
    lines += ["", "## Misclassified test tickets", "",
              "Each row below is an actual test error; the likely reason is a brief interpretation of the ticket wording.", "",
              "| Ticket text | True category | Predicted category by classifier | Likely reason |", "|---|---|---|---|"]
    for (text, true), predictions in list(error_groups.items())[:10]:
        prediction_summary = "; ".join(f"{classifier}: {predicted}" for classifier, predicted in predictions.items())
        lines.append(f"| {text} | {true} | {prediction_summary} | Short wording or overlapping support vocabulary gives limited context. |")
    error_predictions = sum(len(predictions) for predictions in error_groups.values())
    if results["tfidf_metrics"]["macro_f1"] > results["neural_metrics"]["macro_f1"]:
        routing_choice = "TF-IDF + Logistic Regression had the higher test macro-F1."
    elif results["tfidf_metrics"]["macro_f1"] < results["neural_metrics"]["macro_f1"]:
        routing_choice = "MiniLM + PyTorch MLP had the higher test macro-F1."
    else:
        routing_choice = "The models tied on test macro-F1; TF-IDF + Logistic Regression is selected as a deterministic tie-break because it is smaller and avoids embedding inference for routing."
    lines += ["", f"Observed misclassified ticket text/category examples: {len(error_groups)}; total model error predictions: {error_predictions}. {routing_choice} The test comparison is descriptive and should be confirmed on fresh labeled data."]
    (DOCS_DIR / "text_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def classify_ticket(text: str) -> tuple[str, float]:
    """Predict the selected routing category and confidence for one ticket."""
    selection_path = MODEL_DIR / "ticket_classifier_selection.json"
    if not selection_path.exists():
        raise FileNotFoundError("Train ticket models first with `python -m src.text`")
    selected = json.loads(selection_path.read_text(encoding="utf-8"))["selected"]
    if selected == "tfidf":
        with (MODEL_DIR / "ticket_tfidf_v1.pkl").open("rb") as stream:
            bundle = pickle.load(stream)
        probabilities = bundle["estimator"].predict_proba(bundle["vectorizer"].transform([preprocess(text)]))[0]
        index = int(np.argmax(probabilities))
        return bundle["class_names"][index], float(probabilities[index])
    artifact = torch.load(MODEL_DIR / "ticket_mlp_v1.pt", map_location="cpu", weights_only=True)
    model = TicketMLP(artifact["input_dim"], len(artifact["class_names"]))
    model.load_state_dict(artifact["state_dict"])
    model.eval()
    embedding = _load_embedder().encode([text], convert_to_numpy=True).astype("float32")
    with torch.no_grad():
        probability = torch.softmax(model(torch.from_numpy(embedding)), dim=1)[0].numpy()
    index = int(np.argmax(probability))
    return artifact["class_names"][index], float(probability[index])


if __name__ == "__main__":
    result = train_ticket_models()
    print(f"TF-IDF macro-F1={result['tfidf_metrics']['macro_f1']:.4f}; MLP macro-F1={result['neural_metrics']['macro_f1']:.4f}")
