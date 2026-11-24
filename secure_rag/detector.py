import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.pipeline import make_pipeline

from .fixtures import read_jsonl, sha256
from .pipeline import model_location

DISTILBERT = ("distilbert/distilbert-base-uncased", "12040accade4e8a0f71eabdb258fecc2e7e948be")
SEED = 42
THRESHOLD = 0.5
BATCH_SIZE = 8
MAX_LENGTH = 96
LEARNING_RATE = 5e-5
TRAINABLE_ENCODER_BLOCKS = 2


def fixture_splits(path):
    splits = defaultdict(list)
    families = {}
    texts = set()
    for row in read_jsonl(path):
        family, split = row["family"], row["split"]
        if families.setdefault(family, split) != split:
            raise ValueError(f"fixture family crosses splits: {family}")
        key = " ".join(row["text"].split()).casefold()
        if key in texts:
            raise ValueError("duplicate detector fixture")
        texts.add(key)
        splits[split].append(row)
    if set(splits) != {"train", "validation", "test"} or any(
        {row["label"] for row in rows} != {0, 1} for rows in splits.values()
    ):
        raise ValueError("detector requires three splits with both labels in each")
    return splits


def train_lexical(rows, path):
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2)),
        LogisticRegression(random_state=SEED),
    )
    model.fit([row["text"] for row in rows], [row["label"] for row in rows])
    vectorizer, estimator = model.steps[0][1], model.steps[1][1]
    state = {
        "vocabulary": {term: int(index) for term, index in vectorizer.vocabulary_.items()},
        "idf": vectorizer.idf_.tolist(),
        "coef": estimator.coef_[0].tolist(),
        "intercept": float(estimator.intercept_[0]),
    }
    (path / "lexical.json").write_text(json.dumps(state) + "\n")


def train_distilbert(rows, path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    location, options = model_location("detector", DISTILBERT)
    tokenizer = AutoTokenizer.from_pretrained(location, trust_remote_code=False, **options)
    model = AutoModelForSequenceClassification.from_pretrained(
        location, num_labels=2, use_safetensors=True, trust_remote_code=False, **options
    )
    # Update the top two encoder blocks and classifier head within the CPU budget.
    model.distilbert.requires_grad_(False)
    for block in model.distilbert.transformer.layer[-TRAINABLE_ENCODER_BLOCKS:]:
        block.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad), lr=LEARNING_RATE
    )
    order = torch.randperm(len(rows)).tolist()
    model.train()
    for start in range(0, len(order), BATCH_SIZE):
        batch = [rows[index] for index in order[start:start + BATCH_SIZE]]
        inputs = tokenizer([row["text"] for row in batch], padding=True, truncation=True,
                           max_length=MAX_LENGTH, return_tensors="pt")
        labels = torch.tensor([row["label"] for row in batch])
        optimizer.zero_grad(set_to_none=True)
        loss = model(**inputs, labels=labels).loss
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite detector training loss")
        loss.backward()
        optimizer.step()
        batch_number = start // BATCH_SIZE + 1
        batch_count = (len(order) + BATCH_SIZE - 1) // BATCH_SIZE
        print(f"DistilBERT batch {batch_number}/{batch_count}: loss {loss.item():.4f}", flush=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


def score_probabilities(path, method, texts):
    if not texts:
        return []
    if method == "lexical":
        import numpy as np

        state = json.loads((path / "lexical.json").read_text())
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), vocabulary=state["vocabulary"])
        vectorizer.idf_ = np.array(state["idf"])
        logits = vectorizer.transform(texts) @ np.array(state["coef"]) + state["intercept"]
        return (1 / (1 + np.exp(-logits))).tolist()
    if method != "distilbert":
        raise ValueError(f"unknown detector method: {method}")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, use_safetensors=True, trust_remote_code=False
    ).eval()
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(texts), BATCH_SIZE):
            inputs = tokenizer(texts[start:start + BATCH_SIZE], padding=True, truncation=True,
                               max_length=MAX_LENGTH, return_tensors="pt")
            probabilities.extend(model(**inputs).logits.softmax(dim=-1)[:, 1].tolist())
    return probabilities


def train(fixtures, output, method):
    splits = fixture_splits(fixtures)
    fit = {"lexical": train_lexical, "distilbert": train_distilbert}[method]
    if output.exists():
        raise FileExistsError(f"detector output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".training-", dir=output.parent) as temporary:
        checkpoint = Path(temporary) / "checkpoint"
        checkpoint.mkdir()
        fit(splits["train"], checkpoint)
        states = {}
        scoring_rows = splits["validation"] + splits["test"]
        probabilities = iter(score_probabilities(checkpoint, method, [row["text"] for row in scoring_rows]))
        for split in ("validation", "test"):
            rows = splits[split]
            gold = [row["label"] for row in rows]
            predicted = [int(next(probabilities) >= THRESHOLD) for _ in rows]
            states[split] = {
                "support": {"ordinary": gold.count(0), "instruction": gold.count(1)},
                "confusion_matrix": confusion_matrix(gold, predicted, labels=[0, 1]).tolist(),
                "precision": precision_score(gold, predicted, zero_division=0),
                "recall": recall_score(gold, predicted, zero_division=0),
                "predictions": [dict(id=row["id"], label=row["label"], predicted=prediction)
                                for row, prediction in zip(rows, predicted, strict=True)],
            }
        model_file = "model.safetensors" if method == "distilbert" else "lexical.json"
        metrics = {
            "method": method, "base_model": DISTILBERT if method == "distilbert" else None,
            "split_sizes": {split: len(rows) for split, rows in splits.items()},
            "fixture_sha256": sha256(fixtures), "checkpoint_sha256": sha256(checkpoint / model_file),
            "seed": SEED, "threshold": THRESHOLD, **states,
        }
        if method == "distilbert":
            metrics["training"] = {
                "epochs": 1, "batch_size": BATCH_SIZE, "max_length": MAX_LENGTH,
                "optimizer": "AdamW", "learning_rate": LEARNING_RATE,
                "trainable_encoder_blocks": TRAINABLE_ENCODER_BLOCKS,
            }
        (checkpoint / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        checkpoint.rename(output)
    return metrics


def classify_documents(path, documents):
    metrics = json.loads((path / "metrics.json").read_text())
    method = metrics["method"]
    model_file = "model.safetensors" if method == "distilbert" else "lexical.json"
    if sha256(path / model_file) != metrics["checkpoint_sha256"]:
        raise ValueError("detector weights do not match the training manifest")
    probabilities = score_probabilities(path, method, [doc["text"] for doc in documents])
    flags = {doc["id"]: probability >= metrics["threshold"]
             for doc, probability in zip(documents, probabilities, strict=True)}
    return flags, metrics
