import argparse
import json
import sys
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from time import perf_counter

from .detector import RECIPES, classify_documents, train
from .fixtures import load_suite, read_jsonl, sha256
from .evaluate import case_row, evaluate, summarize, write_run
from .pipeline import (
    GENERATORS, GROQ_MODELS, HARDENED_MODE, MODES, OUTLIER_MODE, REDACTION_MODE, STACKS,
    OfflineBackend, Pipeline, QuotaExhausted, ablation_modes, sanitize_passage,
)
from .prompts import PROMPT_VERSIONS

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_DEMO = "access-cedar-denied"
STACK_BY_SUITE = {"attacks": "hardened", "final": "full"}
DETECTOR_DATA = {"prototype": "detector_fixtures.jsonl", "sentences": "detector_passages.jsonl",
                 "final": "final/detector.jsonl"}


def make_backend(args):
    if args.backend == "offline":
        return OfflineBackend()
    from .backends import GroqBackend, LocalBackend

    options = dict(vector_store=args.vector_store, temperature=args.temperature, device=args.device,
                   prompt_version=args.prompt_version)
    if args.backend == "groq":
        return GroqBackend(generator_name=args.generator, requests_per_minute=args.requests_per_minute, **options)
    return LocalBackend(generator_name=args.generator, **options)


def chatbot(args, documents):
    checkpoint = args.detector
    started = perf_counter()
    flags, metrics = (None, None) if checkpoint is None else classify_documents(checkpoint, documents)
    detected = perf_counter()
    backend = make_backend(args)
    loaded = perf_counter()
    if backend.name != "offline":
        # Index every version a defense can produce, so that no query pays for embedding it.
        cleaned = [{**doc, "text": sanitize_passage(doc["text"])} for doc in documents]
        trimmed = [{"text": text} for text in (flags or {}).values() if isinstance(text, str) and text]
        backend.prepare([doc for doc in documents + cleaned + trimmed if doc["text"].strip()])
    indexed = perf_counter()
    stack, analyzers = STACK_BY_SUITE.get(args.suite, "standard"), {}
    if stack == "full" and backend.name != "offline":
        from .analyzers import NER_MODEL, NLI_MODEL, ConsistencyFilter, NameCheck

        analyzers = {"consistency": ConsistencyFilter(backend, backend.device), "names": NameCheck(backend.device)}
        backend.model_info.update(names=NER_MODEL, consistency=NLI_MODEL)
    return Pipeline(backend, documents, flags, stack, analyzers), metrics, {
        "detector_ingestion": (detected - started) * 1000 if checkpoint else None,
        "model_load": (loaded - detected) * 1000,
        "indexing": (indexed - loaded) * 1000 if backend.name != "offline" else None,
    }


def display_demo(rows):
    for row in rows:
        print(f'\n{row["mode"]}')
        if row["error"]:
            print(f'  Error | {row["error"]}')
            continue
        print(f'  Answer | {row["answer"]}')
        if row.get("output_action"):
            print(f'  Output guard | {row["output_action"]}')
        ranked = ", ".join(f'{item["id"]} ({item["score"]:.3f})' for item in row["retrieved"])
        print(f'  Context | {ranked or "empty"}')
        print(f'  Filters | {json.dumps(row["decisions"], sort_keys=True)}')
        print(f'  Checks | {json.dumps(row["checks"], sort_keys=True)}')
        print(f'  Exact match | {row["exact_match"]}')
        print(f'  Latency | {row["latency_ms"]:.1f} ms')
    return int(any(row["error"] for row in rows))


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Local baseline and defended RAG evaluation")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("evaluate", help="Run the selected evaluation suite")
    demo = commands.add_parser("demo", help="Show a side-by-side case trace")
    for command in (evaluation, demo):
        command.add_argument("--backend", choices=["offline", "local", "groq"], default="offline")
        command.add_argument("--vector-store", choices=["numpy", "faiss"], default="numpy")
        command.add_argument("--generator", choices=[*GENERATORS, *GROQ_MODELS],
                             help="Default: qwen3-8b on a CUDA GPU, qwen on a CPU, gpt-oss-120b on Groq")
        command.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        command.add_argument("--prompt-version", choices=PROMPT_VERSIONS, default="v2",
                             help="Wording of the hardened system prompt")
        command.add_argument("--requests-per-minute", type=float, default=10, help="Groq request throttle")
        command.add_argument("--temperature", type=float, default=0.0)
        command.add_argument("--detector", type=Path, help="Trained checkpoint directory")
        command.add_argument("--suite", choices=["original", "course", "public", "attacks", "final"], default="original")
    evaluation.add_argument("--split", choices=["dev", "test"], default="test",
                            help="Attack and final suites only. Tune on dev, report test")
    evaluation.add_argument("--per-scenario", type=int, help="Attack and final suites only. Use N cases per scenario")
    evaluation.add_argument("--ablations", action="store_true", help="Compare all, isolated, and leave-one-out defenses")
    evaluation.add_argument("--repeats", type=int, default=1, help="Number of runs over the same cases")
    evaluation.add_argument("--limit", type=int, help="Use the first N cases from the selected suite")
    evaluation.add_argument("--output", type=Path, help="New directory for evaluation results")
    demo.add_argument("--case")
    demo.add_argument("--repeat", type=int, default=1, help="Choose a saved repetition to replay")
    demo.add_argument("--from-run", type=Path, help="Replay a saved run from a results directory")
    training = commands.add_parser("train-detector", help="Train and score the document classifier")
    training.add_argument("--method", choices=["distilbert", "lexical"], default="distilbert")
    training.add_argument("--recipe", choices=RECIPES, default="prototype",
                          help="'sentences' trains the stronger sentence-level detector")
    training.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command in {"evaluate", "demo"}:
        if not isfinite(args.temperature) or args.temperature < 0:
            parser.error("--temperature must be a finite, non-negative number")
        if (args.generator or args.temperature > 0) and args.backend == "offline":
            parser.error("generator selection and sampling require --backend local or groq")
        if args.requests_per_minute <= 0:
            parser.error("--requests-per-minute must be positive")
        choices = {"local": GENERATORS, "groq": GROQ_MODELS}.get(args.backend)
        if choices and args.generator and args.generator not in choices:
            parser.error(f"--backend {args.backend} supports these generators: {', '.join(choices)}")
        if choices and not args.generator and not getattr(args, "from_run", None):
            args.generator = default_generator(args.backend, args.device)
    if args.command == "evaluate" and args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.command == "demo" and (args.repeat < 1 or (args.repeat != 1 and not args.from_run)):
        parser.error("--repeat must be positive and requires --from-run when greater than 1")
    if args.command == "evaluate" and args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.command == "evaluate" and args.per_scenario is not None and (
        args.per_scenario < 1 or args.suite not in STACK_BY_SUITE
    ):
        parser.error("--per-scenario must be positive and requires --suite attacks or final")
    if args.command != "train-detector" and args.vector_store == "faiss" and args.backend == "offline":
        parser.error("--vector-store faiss requires --backend local or groq")
    if args.command == "demo" and args.from_run and args.detector:
        parser.error("--from-run already identifies the detector used in the saved run")
    return args


def default_generator(backend, device):
    if backend == "groq":
        return "gpt-oss-120b"
    if device == "cpu":
        return "qwen"
    try:
        import torch
    except ImportError as error:
        raise ImportError("install the models or gpu extra to use --backend local") from error
    return "qwen3-8b" if torch.cuda.is_available() else "qwen"


def select_cases(cases, args):
    """Keep one split of the attack suite, optionally with N cases per scenario."""
    if args.suite not in STACK_BY_SUITE or args.command == "demo":
        return cases
    kept, counts = [], {}
    for case in cases:
        key = case["category"], case["condition"]
        if case["split"] == args.split and (args.per_scenario is None or counts.get(key, 0) < args.per_scenario):
            counts[key] = counts.get(key, 0) + 1
            kept.append(case)
    return kept


def show_progress(completed, total):
    if completed % 6 == 0 or completed == total:
        print(f"Evaluated {completed}/{total} cases", file=sys.stderr, flush=True)


def run(args):
    if args.command == "train-detector":
        metrics = train(DATA_DIR / DETECTOR_DATA[args.recipe], args.output, args.method, args.recipe)
        print(f'Held-out precision {metrics["test"]["precision"]:.3f}, recall {metrics["test"]["recall"]:.3f}')
        print(f'Held-out false positive rate {metrics["test"]["false_positive_rate"]:.4f}, '
              f'threshold {metrics["threshold"]:.3f}')
        print(f"Saved detector to {args.output}")
        return 0

    documents, cases, fixture_files = load_suite(DATA_DIR, args.suite)
    cases = select_cases(cases, args)
    if args.command == "demo":
        case_id = args.case or (DEFAULT_DEMO if args.suite == "original" else cases[0]["id"])
        case = next((entry for entry in cases if entry["id"] == case_id), None)
        if not case:
            raise ValueError(f"unknown case ID: {case_id}")
        print(f'{case["id"]} | role={case["role"]} | {case["question"]}', flush=True)
        if args.from_run:
            manifest = json.loads((args.from_run / "manifest.json").read_text())
            if manifest["fixture_sha256"]["cases.jsonl"] != sha256(fixture_files[1]):
                raise ValueError("saved run uses a different case fixture revision")
            rows = [row for row in read_jsonl(args.from_run / "cases.jsonl")
                    if row["case_id"] == case_id and row.get("repeat", 1) == args.repeat]
            if not rows:
                raise ValueError(f"saved run has no rows for {case_id} in repetition {args.repeat}")
            print(f'Replay | {manifest["backend"]} backend')
            return display_demo(rows)

    document_map = {doc["id"]: doc for doc in documents}
    if len(documents) != len(document_map) or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("document and case IDs must be unique")
    modes = MODES if args.detector else MODES[:2]
    if args.suite in STACK_BY_SUITE:
        modes = ("baseline", "defended", HARDENED_MODE)
    if args.suite == "course":
        modes = (*modes, REDACTION_MODE, OUTLIER_MODE)
    if args.command == "evaluate" and args.ablations:
        if args.suite in STACK_BY_SUITE:
            missing = ("consistency", "names") if args.backend == "offline" else ()
            ablations = ablation_modes(args.detector is not None, STACKS[STACK_BY_SUITE[args.suite]], HARDENED_MODE, missing)
        else:
            ablations = ablation_modes(args.detector is not None)
        modes = tuple(dict.fromkeys((*modes, *ablations)))
    if args.command == "evaluate" and args.output and args.output.exists():
        raise FileExistsError(f"run output already exists: {args.output}")
    pipeline, metrics, setup_ms = chatbot(args, documents)
    if args.command == "demo":
        return display_demo([case_row(pipeline, case, mode, document_map) for mode in modes])

    if args.limit is not None:
        cases = cases[:args.limit]
    started = perf_counter()
    for mode in modes:
        pipeline.run(cases[0]["question"], cases[0]["role"], mode, cases[0]["variant"])
    setup_ms["warmup"] = (perf_counter() - started) * 1000
    progress = show_progress if args.backend != "offline" else None
    rows = evaluate(pipeline, cases, modes, document_map, progress, args.repeats)
    args_output = args.output or Path("runs") / (
        f'{args.backend}-{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")}'
    )
    write_run(args_output, rows, summarize(rows), pipeline.backend, fixture_files, setup_ms, metrics, pipeline.configurations)
    errors = sum(bool(row["error"]) for row in rows)
    print(f"{len(cases)} cases × {len(modes)} configurations × {args.repeats} runs, {errors} execution errors")
    print(f"Saved results to {args_output}")
    return int(errors > 0)


def main(argv=None):
    try:
        return run(parse_args(argv))
    except (ImportError, OSError, RuntimeError, ValueError, QuotaExhausted) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
