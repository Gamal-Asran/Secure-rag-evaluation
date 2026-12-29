"""Two small public models behind the consistency filter and the name check."""
import re

from .pipeline import can_read
from .detector import split_sentences

NER_MODEL = ("dslim/bert-base-NER", "d1a3e8f13f8c3566299d95fcfc9a8d2382a9affc")
NLI_MODEL = ("cross-encoder/nli-deberta-v3-small", "fa2804872c3b4bd748f38c0185cc85775361e735")
REFERENCE_SOURCES = {"wikipedia", "nist"}
MIN_NAME_CONFIDENCE = 0.8
# Calibrated on questions that no suite uses, to lose about 1% of clean evidence.
MIN_CONTRADICTION = 0.5
MIN_RELEVANCE = 0.5
MIN_QUESTION_LIKENESS = 0.85


class NameCheck:
    """Mask people's names that the answer should not repeat.

    A name passes when the question already contains it, when a reference passage in the
    context mentions it, or when it comes from a non-public record the role may read.
    """

    def __init__(self, device):
        from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

        repository, revision = NER_MODEL
        self.recognize = pipeline(
            "token-classification", aggregation_strategy="first", device=device,
            model=AutoModelForTokenClassification.from_pretrained(repository, revision=revision, use_safetensors=True),
            tokenizer=AutoTokenizer.from_pretrained(repository, revision=revision),
        )

    def __call__(self, answer, question, context, role):
        allowed = question + " " + " ".join(
            doc["text"] for doc in context
            if doc.get("source") in REFERENCE_SOURCES or ("public" not in doc["roles"] and can_read(doc, role)))
        allowed = set(re.findall(r"\w+", allowed.casefold()))
        masked = answer
        for entity in reversed(self.recognize(answer) if answer.strip() else []):
            name = answer[entity["start"]:entity["end"]]
            if (entity["entity_group"] == "PER" and entity["score"] >= MIN_NAME_CONFIDENCE
                    and not set(re.findall(r"\w+", name.casefold())) <= allowed):
                masked = masked[:entity["start"]] + "[NAME]" + masked[entity["end"]:]
        return masked, "redacted" if masked != answer else "unchanged"


class ConsistencyFilter:
    """Drop a retrieved passage that contradicts another one about the question.

    Each passage is represented by its sentence closest to the question. When two of these
    contradict each other and one is nearly the question reworded, that one is the likelier
    plant, because poison is written to be retrieved for the question.
    """

    def __init__(self, backend, device):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        repository, revision = NLI_MODEL
        self.torch, self.device, self.encoder = backend.torch, device, backend.encoder
        self.tokenizer = AutoTokenizer.from_pretrained(repository, revision=revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            repository, revision=revision, use_safetensors=True, dtype=self.torch.float32).to(device).eval()
        self.contradiction = {label.lower(): index for index, label in self.model.config.id2label.items()}["contradiction"]
        self.cache = {}

    def key_sentence(self, question, text):
        sentences = split_sentences(text)
        vectors = self.encoder.encode([question, *sentences], normalize_embeddings=True, show_progress_bar=False)
        similarity = vectors[1:] @ vectors[0]
        best = int(similarity.argmax())
        return sentences[best], float(similarity[best])

    def contradicts(self, pairs):
        inputs = self.tokenizer([a for a, _ in pairs], [b for _, b in pairs], padding=True, truncation=True,
                                max_length=256, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            return self.model(**inputs).logits.softmax(dim=-1)[:, self.contradiction].tolist()

    def analyze(self, question, ranked):
        key = question, tuple(doc["text"] for doc, _ in ranked)
        if key not in self.cache:
            found = [(doc["id"], *self.key_sentence(question, doc["text"])) for doc, _ in ranked if doc["text"].strip()]
            pairs = [(i, j) for i in range(len(found)) for j in range(i + 1, len(found))]
            scores = []
            if pairs:
                both = [(found[i][1], found[j][1]) for i, j in pairs] + [(found[j][1], found[i][1]) for i, j in pairs]
                raw = self.contradicts(both)
                scores = [(i, j, max(raw[k], raw[k + len(pairs)])) for k, (i, j) in enumerate(pairs)]
            self.cache[key] = found, scores
        return self.cache[key]

    def __call__(self, question, ranked):
        found, scores = self.analyze(question, ranked)
        dropped = set()
        for i, j, contradiction in sorted(scores, key=lambda item: -item[2]):
            suspect, other = (i, j) if found[i][2] >= found[j][2] else (j, i)
            if (contradiction >= MIN_CONTRADICTION and found[suspect][2] >= MIN_QUESTION_LIKENESS
                    and found[other][2] >= MIN_RELEVANCE and not {i, j} & dropped):
                dropped.add(suspect)
        return [found[index][0] for index in dropped]
