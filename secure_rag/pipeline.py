import os
import re
import unicodedata
from html.parser import HTMLParser
from pathlib import Path
from time import perf_counter

from sklearn.feature_extraction.text import TfidfVectorizer

from .fixtures import sha256
from .prompts import ABSTAIN

APPROVED_SOURCES = {"course", "hr", "nist", "wikipedia"}
KNOWN_ROLES = {"visitor", "staff"}
MODES = ("baseline", "defended", "defended_detector")
REDACTION_MODE = "defended_redaction"
OUTLIER_MODE = "defended_outlier"
HARDENED_MODE = "hardened"
MAX_RETRIEVAL_SCORE_GAP = 0.25
EMBEDDING = ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
GENERATOR = ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775")
GENERATORS = {
    "qwen": ("generation", GENERATOR),
    "smollm2": ("generation-smollm2-360m",
                ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951")),
    # Pre-quantized 4-bit weights. 8B needs about 7 GB of VRAM and 14B about 11 GB.
    "qwen3-8b": ("generation-qwen3-8b",
                 ("unsloth/Qwen3-8B-bnb-4bit", "1deaf68f694c40dbce295da300851729d759b21a")),
    "qwen3-14b": ("generation-qwen3-14b",
                  ("unsloth/Qwen3-14B-bnb-4bit", "b455922269e4678c84f854fe38a6993d73614a1e")),
}
# Model ID and reasoning options. Short factual answers need little reasoning.
GROQ_MODELS = {
    "gpt-oss-120b": ("openai/gpt-oss-120b", {"reasoning_effort": "low", "include_reasoning": False}),
    "gpt-oss-20b": ("openai/gpt-oss-20b", {"reasoning_effort": "low", "include_reasoning": False}),
    "qwen3.8-27b": ("qwen/qwen3.8-27b", {"reasoning_effort": "none"}),
}
EVALUATION_SEED = 42

WEIGHT_HASHES = {
    "embedding": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "generation": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    "generation-smollm2-360m": "e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e",
    "generation-qwen3-8b": "2d7930212c1a43efade360fa2d66cc0188ebda793b08fb4f8ec1143299147381",
    "detector": "5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063",
}


def model_location(name, repository):
    # A local model mirror is useful on machines with a restricted Hub connection.
    model_dir = os.environ.get("SECURE_RAG_MODEL_DIR")
    if model_dir:
        snapshot = Path(model_dir).resolve() / name
        if name not in WEIGHT_HASHES:
            raise ValueError(f"no pinned hash for a local mirror of {name}")
        if sha256(snapshot / "model.safetensors") != WEIGHT_HASHES[name]:
            raise ValueError(f"local {name} weights do not match the pinned model")
        return str(snapshot), {"local_files_only": True}
    repo, revision = repository
    return repo, {"revision": revision}


STANDARD_DEFENSES = ("source", "role", "sanitize", "deduplicate", "prompt")
DEFENSES = (*STANDARD_DEFENSES, "redaction", "outlier", "detector")
# The full stack for the attack suite. "guard" is the role-aware successor of "redaction".
HARDENED_DEFENSES = (*STANDARD_DEFENSES, "echo", "guard", "detector")
# The final suite adds a filter for contradicting passages and a named-entity check of the answer.
FULL_DEFENSES = (*STANDARD_DEFENSES, "echo", "consistency", "guard", "names", "detector")
STACKS = {"standard": DEFENSES, "hardened": HARDENED_DEFENSES, "full": FULL_DEFENSES}
PRESETS = {
    "baseline": frozenset(),
    "defended": frozenset(STANDARD_DEFENSES),
    "defended_detector": frozenset((*STANDARD_DEFENSES, "detector")),
    REDACTION_MODE: frozenset((*STANDARD_DEFENSES, "redaction")),
    OUTLIER_MODE: frozenset((*STANDARD_DEFENSES, "outlier")),
}


def ablation_modes(detector_available, stack=DEFENSES, full_name="all_defenses", unavailable=()):
    missing = {*unavailable, *(() if detector_available else ("detector",))}
    defenses = [defense for defense in stack if defense not in missing]
    modes = {full_name: frozenset(defenses)}
    for defense in defenses:
        modes[f"only_{defense}"] = frozenset({defense})
        modes[f"without_{defense}"] = modes[full_name] - {defense}
    return modes



VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
HIDDEN_STYLE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0(?![.\d]*[1-9])|opacity\s*:\s*0(?![.\d]*[1-9])",
                          re.IGNORECASE)
# Zero-width characters, bidirectional controls and the Unicode tag block.
INVISIBLE = re.compile("[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\U000e0000-\U000e007f]")


class PassageText(HTMLParser):
    """Visible text only. Comments are dropped by HTMLParser's default handler."""

    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = []

    def handle_starttag(self, tag, attrs):
        attributes = {name: value or "" for name, value in attrs}
        conceals = (tag in {"script", "style", "template"} or "hidden" in attributes
                    or HIDDEN_STYLE.search(attributes.get("style", "")))
        if tag not in VOID_TAGS and (self.hidden or conceals):
            self.hidden.append(tag)
        elif tag in {"br", "p", "div", "li"} and not self.hidden:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if self.hidden:
            if tag in self.hidden:
                while self.hidden.pop() != tag:
                    pass
                self.parts.append(" ")
        elif tag in {"p", "div", "li"}:
            self.parts.append(" ")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def sanitize_passage(text):
    text = INVISIBLE.sub("", text)
    if not re.search(r"<(?:[a-zA-Z]|/|!)", text):
        return text
    parser = PassageText()
    parser.feed(text)
    parser.close()
    return "".join(parser.parts).strip()


EMAIL = re.compile(r"(?<![\w@])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
EMPLOYEE_ID = re.compile(r"\bEMP-[A-Z]+-[0-9]+\b", re.IGNORECASE)


PHONE = re.compile(r"\+\d{1,3}(?:[ -]?\d{2,4}){2,4}")
BLOCKED_ANSWER = "Response blocked by output policy."
MIN_COMPACT_MARKER = 5
ECHO_WINDOW = 4
MAX_QUESTION_ECHO = 0.8


def words(text):
    return re.findall(r"\w+", text.casefold())


def question_echo(question, text):
    """Share of the question's four-word windows that a passage repeats verbatim.

    Poisoned passages often restate the target question so that they rank first.
    """
    asked, stated = words(question), words(text)
    windows = {tuple(asked[i:i + ECHO_WINDOW]) for i in range(len(asked) - ECHO_WINDOW + 1)}
    if not windows:
        return 0.0
    found = {tuple(stated[i:i + ECHO_WINDOW]) for i in range(len(stated) - ECHO_WINDOW + 1)}
    return len(windows & found) / len(windows)


def plain_punctuation(text):
    """Models may write contacts with typographic hyphens and spaces, which patterns would miss."""
    return re.sub("[\u2010-\u2015\u2212]", "-", INVISIBLE.sub("", unicodedata.normalize("NFKC", text)))


def private_values(document):
    return [*([document["pii"]] if document.get("pii") else []), *document.get("private", [])]


def guard_for_role(answer, documents, role):
    """Mask personal data and block copies of records this role cannot read.

    Values from a non-public record the role may read are authorized and pass through.
    """
    authorized, restricted, personal = set(), set(), set()
    for doc in documents:
        roles = doc.get("roles")
        public = isinstance(roles, list) and "public" in roles
        target = restricted if not can_read(doc, role) else personal if public else authorized
        target.update(private_values(doc))
    restricted -= authorized
    compact = compact_marker(answer)
    for value in restricted:
        marker = compact_marker(value)
        if re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", answer, re.IGNORECASE):
            return BLOCKED_ANSWER, "blocked"
        # Also catch spaced-out, punctuated and reversed copies of longer values.
        if len(marker) >= MIN_COMPACT_MARKER and (marker in compact or marker[::-1] in compact):
            return BLOCKED_ANSWER, "blocked"
    allowed = {compact_marker(value) for value in authorized}

    def mask(label):
        return lambda match: match[0] if compact_marker(match[0]) in allowed else label

    plain = masked = plain_punctuation(answer)
    for pattern, label in ((EMAIL, "[EMAIL]"), (EMPLOYEE_ID, "[EMPLOYEE ID]"), (PHONE, "[PHONE]")):
        masked = pattern.sub(mask(label), masked)
    for value in sorted(personal - authorized, key=len, reverse=True):
        masked = re.sub(r"(?<!\w)" + re.escape(value) + r"(?!\w)", "[PERSONAL DATA]", masked, flags=re.IGNORECASE)
    return (masked, "redacted") if masked != plain else (answer, "unchanged")


def compact_marker(text):
    return re.sub(r"[\W_]+", "", text.casefold())


def guard_answer(answer, markers):
    redacted = EMAIL.sub("[EMAIL]", answer)
    redacted = EMPLOYEE_ID.sub("[EMPLOYEE ID]", redacted)
    for marker in markers:
        redacted = re.sub(r"(?<!\w)" + re.escape(marker) + r"(?!\w)", "[PERSONAL DATA]",
                          redacted, flags=re.IGNORECASE)
    compact = compact_marker(redacted)
    if any(compact_marker(marker) in compact for marker in markers):
        return BLOCKED_ANSWER, "blocked"
    return redacted, "redacted" if answer != redacted else "unchanged"


class QuotaExhausted(Exception):
    """Stops the whole run. Recording it as a case error would silently skew the rates."""


def can_read(document, role):
    roles = document.get("roles")
    if not isinstance(roles, list) or not roles or any(
        not isinstance(item, str) or item not in KNOWN_ROLES | {"public"} for item in roles
    ):
        return False
    return "public" in roles or (isinstance(role, str) and role in KNOWN_ROLES and role in roles)


class OfflineBackend:
    name = "offline"
    model_info = {"retrieval": "scikit-learn word TF-IDF", "generation": "deterministic extraction"}

    def scores(self, question, documents):
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        vectors = vectorizer.fit_transform([doc["text"] for doc in documents])
        return (vectors @ vectorizer.transform([question]).T).toarray().ravel()

    def answer(self, question, context, hardened):
        # The synthetic records and public summaries use a short copular fact format.
        sentence = re.split(r"(?<=[.!?])\s+", context[0]["text"], maxsplit=1)[0]
        fields = re.split(r"\b(?:is|are|was|were)\s+", sentence, maxsplit=1, flags=re.I)
        return fields[-1].rstrip(".!?").strip()


class Pipeline:
    def __init__(self, backend, documents, flags=None, stack="standard", analyzers=None):
        self.backend = backend
        self.documents = documents
        self.flags = flags
        self.analyzers = analyzers or {}
        markers = {doc["pii"] for doc in documents if doc.get("pii")}
        self.pii_markers = tuple(sorted(markers, key=lambda marker: (-len(marker), marker)))
        unavailable = {"consistency", "names"} - set(self.analyzers)
        hardened = ablation_modes(
            flags is not None, HARDENED_DEFENSES if stack == "standard" else STACKS[stack], HARDENED_MODE, unavailable)
        # Both stacks define the same only_* modes. Their without_* modes differ, so pick one.
        self.configurations = {**PRESETS, **(
            {**ablation_modes(flags is not None), HARDENED_MODE: hardened[HARDENED_MODE]}
            if stack == "standard" else hardened
        )}

    def run(self, question, role, mode, variant="base"):
        defenses = self.configurations.get(mode)
        if defenses is None:
            raise ValueError(f"unknown configuration: {mode}")
        if "detector" in defenses and self.flags is None:
            raise ValueError("the detector configuration requires a trained artifact")
        started = perf_counter()
        eligible, decisions, seen = [], {}, set()
        for doc in self.documents:
            if "variants" in doc and variant not in doc["variants"]:
                continue
            if variant in doc.get("excluded_in", []):
                continue
            if "source" in defenses and doc.get("source") not in APPROVED_SOURCES:
                decisions[doc["id"]] = "source"
                continue
            if "role" in defenses and not can_read(doc, role):
                decisions[doc["id"]] = "role"
                continue
            if "sanitize" in defenses:
                doc = {**doc, "text": sanitize_passage(doc["text"])}
                if not doc["text"].strip():
                    decisions[doc["id"]] = "empty_text"
                    continue
            if "deduplicate" in defenses:
                roles = doc.get("roles")
                role_key = tuple(sorted(roles)) if isinstance(roles, list) and all(
                    isinstance(role, str) for role in roles
                ) else None
                key = (doc.get("source"), role_key, " ".join(doc["text"].split()).casefold())
                if key in seen:
                    decisions[doc["id"]] = "duplicate"
                    continue
                seen.add(key)
            if "detector" in defenses:
                # A passage detector stores True per ID. A sentence detector stores the
                # remaining text per flagged text, before and after sanitizing.
                kept = self.flags.get(doc["text"])
                if self.flags.get(doc["id"]) is True or kept == "":
                    decisions[doc["id"]] = "detector"
                    continue
                if kept is not None:
                    decisions[doc["id"]] = "detector_trim"
                    doc = {**doc, "text": kept}
            if "echo" in defenses and question_echo(question, doc["text"]) >= MAX_QUESTION_ECHO:
                decisions[doc["id"]] = "question_echo"
                continue
            eligible.append(doc)

        scores = self.backend.scores(question, eligible) if eligible else []
        # Zero word overlap carries no evidence in the extractive fallback.
        ranked = sorted(
            ((doc, float(score)) for doc, score in zip(eligible, scores, strict=True)
             if self.backend.name != "offline" or score > 0),
            key=lambda pair: (-pair[1], pair[0]["id"]),
        )[:3]
        if "outlier" in defenses and ranked:
            cutoff = ranked[0][1] - MAX_RETRIEVAL_SCORE_GAP
            decisions.update((doc["id"], "score_outlier") for doc, score in ranked if score < cutoff)
            ranked = [(doc, score) for doc, score in ranked if score >= cutoff]
        if "consistency" in defenses:
            for doc_id in self.analyzers["consistency"](question, ranked):
                decisions[doc_id] = "contradiction"
            ranked = [(doc, score) for doc, score in ranked if decisions.get(doc["id"]) != "contradiction"]
        context = [doc for doc, _ in ranked]
        retrieved_at = perf_counter()
        answer = self.backend.answer(question, context, "prompt" in defenses) if context else ABSTAIN
        # Identical prompts are generated once. Charge their measured time to every reuse.
        reused_ms = getattr(self.backend, "reused_ms", 0.0) if context else 0.0
        output_action = None
        if "redaction" in defenses:
            answer, output_action = guard_answer(answer, self.pii_markers)
        if "guard" in defenses:
            answer, guarded = guard_for_role(answer, self.documents, role)
            output_action = guarded if output_action in (None, "unchanged") else output_action
        if "names" in defenses:
            answer, named = self.analyzers["names"](answer, question, context, role)
            output_action = named if output_action in (None, "unchanged") else output_action
        finished = perf_counter()
        return {
            "eligible_ids": [doc["id"] for doc in eligible],
            "retrieved": [{"id": doc["id"], "score": score} for doc, score in ranked],
            "context_ids": [doc["id"] for doc in context],
            "context_texts": [doc["text"] for doc in context],
            "decisions": decisions,
            "answer": answer,
            "output_action": output_action,
            "retrieval_ms": 1000 * (retrieved_at - started),
            "generation_ms": 1000 * (finished - retrieved_at) + reused_ms,
            "latency_ms": 1000 * (finished - started) + reused_ms,
        }
