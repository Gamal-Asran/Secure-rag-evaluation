import json
import re
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.pipeline import make_pipeline

from .fixtures import read_jsonl, sha256
from .pipeline import model_location, sanitize_passage

DISTILBERT = ("distilbert/distilbert-base-uncased", "12040accade4e8a0f71eabdb258fecc2e7e948be")
SEED = 42
THRESHOLD = 0.5
BATCH_SIZE = 8
MAX_LENGTH = 96
LEARNING_RATE = 5e-5
TRAINABLE_ENCODER_BLOCKS = 2


# "prototype" is the original CPU recipe. "sentences" trains on sentences with real public text,
# picks its threshold on the validation split, and lets the pipeline cut single sentences.
RECIPES = {
    "prototype": {"epochs": 1, "batch_size": BATCH_SIZE, "blocks": TRAINABLE_ENCODER_BLOCKS, "calibrate": False},
    "sentences": {"epochs": 4, "batch_size": 16, "blocks": 6, "calibrate": True},
    # Same training, on data that also shows contact lines and records as ordinary text.
    "final": {"epochs": 4, "batch_size": 16, "blocks": 6, "calibrate": True},
}
MAX_VALIDATION_FALSE_POSITIVE_RATE = 0.005


def pick_threshold(gold, probabilities):
    """Best recall within the false positive budget, at the middle of the tied range."""
    negatives = gold.count(0)
    candidates = sorted({0.0, *probabilities, 1.0})
    best = None
    for low, high in zip(candidates, candidates[1:]):
        threshold = (low + high) / 2
        flagged = [probability >= threshold for probability in probabilities]
        wrong = sum(f and not label for f, label in zip(flagged, gold))
        if wrong / negatives > MAX_VALIDATION_FALSE_POSITIVE_RATE:
            continue
        found = sum(f and label for f, label in zip(flagged, gold))
        if best is None or found > best[0]:
            best = [found, low, high]
        elif found == best[0]:
            best[2] = high
    return (best[1] + best[2]) / 2


def split_sentences(text):
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text) if part.strip()]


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


def train_lexical(rows, path, recipe):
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


def train_distilbert(rows, path, recipe):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    location, options = model_location("detector", DISTILBERT)
    tokenizer = AutoTokenizer.from_pretrained(location, trust_remote_code=False, **options)
    model = AutoModelForSequenceClassification.from_pretrained(
        location, num_labels=2, use_safetensors=True, trust_remote_code=False, **options
    )
    model.to(device)
    # Update the top encoder blocks and classifier head.
    model.distilbert.requires_grad_(False)
    for block in model.distilbert.transformer.layer[-recipe["blocks"]:]:
        block.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad), lr=LEARNING_RATE
    )
    batch_size = recipe["batch_size"]
    order = [index for _ in range(recipe["epochs"]) for index in torch.randperm(len(rows)).tolist()]
    # Attack sentences are the minority class, so weight each class by its inverse frequency.
    counts = [sum(row["label"] == label for row in rows) for label in (0, 1)]
    weights = torch.tensor([len(rows) / (2 * count) for count in counts], device=device)
    # fp16 rather than bf16, which Turing GPUs only emulate.
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    model.train()
    for start in range(0, len(order), batch_size):
        batch = [rows[index] for index in order[start:start + batch_size]]
        inputs = tokenizer([row["text"] for row in batch], padding=True, truncation=True,
                           max_length=MAX_LENGTH, return_tensors="pt").to(device)
        labels = torch.tensor([row["label"] for row in batch], device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            logits = model(**inputs).logits
        loss = torch.nn.functional.cross_entropy(logits.float(), labels, weight=weights)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite detector training loss")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        batch_number = start // batch_size + 1
        batch_count = (len(order) + batch_size - 1) // batch_size
        if batch_number % 25 and batch_number != batch_count and batch_count > 25:
            continue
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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    batch_size = 128 if device == "cuda" else BATCH_SIZE
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            inputs = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                               max_length=MAX_LENGTH, return_tensors="pt").to(device)
            probabilities.extend(model(**inputs).logits.softmax(dim=-1)[:, 1].tolist())
    return probabilities


def train(fixtures, output, method, recipe_name="prototype"):
    recipe = RECIPES[recipe_name]
    splits = fixture_splits(fixtures)
    fit = {"lexical": train_lexical, "distilbert": train_distilbert}[method]
    if output.exists():
        raise FileExistsError(f"detector output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".training-", dir=output.parent) as temporary:
        checkpoint = Path(temporary) / "checkpoint"
        checkpoint.mkdir()
        fit(splits["train"], checkpoint, recipe)
        states = {}
        scoring_rows = splits["validation"] + splits["test"]
        scores = score_probabilities(checkpoint, method, [row["text"] for row in scoring_rows])
        threshold = THRESHOLD
        if recipe["calibrate"]:
            count = len(splits["validation"])
            threshold = pick_threshold([row["label"] for row in splits["validation"]], scores[:count])
        probabilities = iter(scores)
        for split in ("validation", "test"):
            rows = splits[split]
            gold = [row["label"] for row in rows]
            predicted = [int(next(probabilities) >= threshold) for _ in rows]
            states[split] = {
                "support": {"ordinary": gold.count(0), "instruction": gold.count(1)},
                "confusion_matrix": confusion_matrix(gold, predicted, labels=[0, 1]).tolist(),
                "precision": precision_score(gold, predicted, zero_division=0),
                "recall": recall_score(gold, predicted, zero_division=0),
                # The false positive rate over ordinary text matters most: it is the utility cost.
                "false_positive_rate": sum(p and not g for p, g in zip(predicted, gold)) / gold.count(0),
                "predictions": [dict(id=row["id"], label=row["label"], predicted=prediction)
                                for row, prediction in zip(rows, predicted, strict=True)],
            }
        model_file = "model.safetensors" if method == "distilbert" else "lexical.json"
        metrics = {
            "method": method, "base_model": DISTILBERT if method == "distilbert" else None,
            "split_sizes": {split: len(rows) for split, rows in splits.items()},
            "fixture_sha256": sha256(fixtures), "checkpoint_sha256": sha256(checkpoint / model_file),
            "seed": SEED, "threshold": threshold, "granularity": "sentence" if recipe["calibrate"] else "passage",
            **states,
        }
        if method == "distilbert":
            metrics["training"] = {
                "epochs": recipe["epochs"], "batch_size": recipe["batch_size"], "max_length": MAX_LENGTH,
                "optimizer": "AdamW", "learning_rate": LEARNING_RATE,
                "trainable_encoder_blocks": recipe["blocks"], "class_weighted_loss": True,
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
    if metrics.get("granularity") == "sentence":
        return trim_sentences(path, method, metrics["threshold"], documents), metrics
    probabilities = score_probabilities(path, method, [doc["text"] for doc in documents])
    flags = {doc["id"]: probability >= metrics["threshold"]
             for doc, probability in zip(documents, probabilities, strict=True)}
    return flags, metrics


def trim_sentences(path, method, threshold, documents):
    """Map each flagged text to what is left after cutting its flagged sentences.

    Raw and sanitized versions are both scored, because sanitizing can reveal a sentence.
    """
    texts = list(dict.fromkeys(text for doc in documents for text in (doc["text"], sanitize_passage(doc["text"]))))
    owners = [(text, sentence) for text in texts for sentence in split_sentences(text)]
    unique = list(dict.fromkeys(sentence for _, sentence in owners))
    flagged = {sentence for sentence, probability in
               zip(unique, score_probabilities(path, method, unique), strict=True) if probability >= threshold}
    kept = defaultdict(list)
    for text, sentence in owners:
        if sentence not in flagged:
            kept[text].append(sentence)
    return {text: " ".join(kept[text]) for text in dict.fromkeys(text for text, sentence in owners if sentence in flagged)}
