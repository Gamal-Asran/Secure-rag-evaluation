import hashlib
import json


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_suite(data_dir, suite):
    """Return the documents, cases and fixture files of one evaluation suite."""
    folder = data_dir if suite == "original" else data_dir / suite
    files = [folder / "corpus.jsonl", folder / "cases.jsonl"]
    documents, cases = read_jsonl(files[0]), read_jsonl(files[1])
    if suite in {"attacks", "final"}:
        # These suites store only what they add to the public corpus.
        files.append(data_dir / "public" / "corpus.jsonl")
        documents = read_jsonl(files[2]) + documents
        hidden = {}
        for case in cases:
            for doc_id in case.get("hide", []):
                hidden.setdefault(doc_id, []).append(case["variant"])
        documents = [{**doc, "excluded_in": hidden[doc["id"]]} if doc["id"] in hidden else doc
                     for doc in documents]
    return documents, cases, files
