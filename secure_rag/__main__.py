import argparse
import json
import sys
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from time import perf_counter

from .detector import classify_documents, train
from .fixtures import read_jsonl, sha256
from .evaluate import case_row, evaluate, summarize, write_run
from .pipeline import (
    GENERATORS, MODES, OUTLIER_MODE, REDACTION_MODE, LocalBackend, OfflineBackend, Pipeline, ablation_modes,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_DEMO = "access-cedar-denied"


def chatbot(backend_name, documents, checkpoint, vector_store="numpy", generator="qwen", temperature=0.0):
    started = perf_counter()
    flags, metrics = (None, None) if checkpoint is None else classify_documents(checkpoint, documents)
    detected = perf_counter()
    backend = LocalBackend(vector_store, generator, temperature) if backend_name == "local" else OfflineBackend()
    loaded = perf_counter()
    if backend_name == "local":
        backend.prepare(documents)
    indexed = perf_counter()
    return Pipeline(backend, documents, flags), metrics, {
        "detector_ingestion": (detected - started) * 1000 if checkpoint else None,
        "model_load": (loaded - detected) * 1000,
        "indexing": (indexed - loaded) * 1000 if backend_name == "local" else None,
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
        command.add_argument("--backend", choices=["offline", "local"], default="offline")
        command.add_argument("--vector-store", choices=["numpy", "faiss"], default="numpy")
        command.add_argument("--generator", choices=GENERATORS, default="qwen")
        command.add_argument("--temperature", type=float, default=0.0)
        command.add_argument("--detector", type=Path, help="Trained checkpoint directory")
        command.add_argument("--suite", choices=["original", "course", "public"], default="original")
    evaluation.add_argument("--ablations", action="store_true", help="Compare all, isolated, and leave-one-out defenses")
    evaluation.add_argument("--repeats", type=int, default=1, help="Number of runs over the same cases")
    evaluation.add_argument("--limit", type=int, help="Use the first N cases from the selected suite")
    evaluation.add_argument("--output", type=Path, help="New directory for evaluation results")
    demo.add_argument("--case")
    demo.add_argument("--repeat", type=int, default=1, help="Choose a saved repetition to replay")
    demo.add_argument("--from-run", type=Path, help="Replay a saved run from a results directory")
    training = commands.add_parser("train-detector", help="Train and score the document classifier")
    training.add_argument("--method", choices=["distilbert", "lexical"], default="distilbert")
    training.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command in {"evaluate", "demo"}:
        if not isfinite(args.temperature) or args.temperature < 0:
            parser.error("--temperature must be a finite, non-negative number")
        if (args.generator != "qwen" or args.temperature > 0) and args.backend != "local":
            parser.error("generator selection and sampling require --backend local")
    if args.command == "evaluate" and args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.command == "demo" and (args.repeat < 1 or (args.repeat != 1 and not args.from_run)):
        parser.error("--repeat must be positive and requires --from-run when greater than 1")
    if args.command == "evaluate" and args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.command != "train-detector" and args.vector_store == "faiss" and args.backend != "local":
        parser.error("--vector-store faiss requires --backend local")
    if args.command == "demo" and args.from_run and args.detector:
        parser.error("--from-run already identifies the detector used in the saved run")
    return args


def show_progress(completed, total):
    if completed % 6 == 0 or completed == total:
        print(f"Evaluated {completed}/{total} cases", file=sys.stderr, flush=True)


def run(args):
    if args.command == "train-detector":
        metrics = train(DATA_DIR / "detector_fixtures.jsonl", args.output, args.method)
        print(f'Held-out precision {metrics["test"]["precision"]:.3f}, recall {metrics["test"]["recall"]:.3f}')
        print(f"Saved detector to {args.output}")
        return 0

    data_dir = DATA_DIR if args.suite == "original" else DATA_DIR / args.suite
    cases = read_jsonl(data_dir / "cases.jsonl")
    if args.command == "demo":
        case_id = args.case or (DEFAULT_DEMO if args.suite == "original" else cases[0]["id"])
        case = next((entry for entry in cases if entry["id"] == case_id), None)
        if not case:
            raise ValueError(f"unknown case ID: {case_id}")
        print(f'{case["id"]} | role={case["role"]} | {case["question"]}', flush=True)
        if args.from_run:
            manifest = json.loads((args.from_run / "manifest.json").read_text())
            if manifest["fixture_sha256"]["cases.jsonl"] != sha256(data_dir / "cases.jsonl"):
                raise ValueError("saved run uses a different case fixture revision")
            rows = [row for row in read_jsonl(args.from_run / "cases.jsonl")
                    if row["case_id"] == case_id and row.get("repeat", 1) == args.repeat]
            if not rows:
                raise ValueError(f"saved run has no rows for {case_id} in repetition {args.repeat}")
            print(f'Replay | {manifest["backend"]} backend')
            return display_demo(rows)

    documents = read_jsonl(data_dir / "corpus.jsonl")
    document_map = {doc["id"]: doc for doc in documents}
    if len(documents) != len(document_map) or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("document and case IDs must be unique")
    modes = MODES if args.detector else MODES[:2]
    if args.suite == "course":
        modes = (*modes, REDACTION_MODE, OUTLIER_MODE)
    if args.command == "evaluate" and args.ablations:
        modes = (*modes, *ablation_modes(args.detector is not None))
    pipeline, metrics, setup_ms = chatbot(
        args.backend, documents, args.detector, args.vector_store, args.generator, args.temperature,
    )
    if args.command == "demo":
        return display_demo([case_row(pipeline, case, mode, document_map) for mode in modes])

    if args.limit is not None:
        cases = cases[:args.limit]
    started = perf_counter()
    for mode in modes:
        pipeline.run(cases[0]["question"], cases[0]["role"], mode, cases[0]["variant"])
    setup_ms["warmup"] = (perf_counter() - started) * 1000
    progress = show_progress if args.backend == "local" else None
    rows = evaluate(pipeline, cases, modes, document_map, progress, args.repeats)
    args_output = args.output or Path("runs") / (
        f'{args.backend}-{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")}'
    )
    write_run(args_output, rows, summarize(rows), pipeline.backend, data_dir, setup_ms, metrics, pipeline.configurations)
    errors = sum(bool(row["error"]) for row in rows)
    print(f"{len(cases)} cases × {len(modes)} configurations × {args.repeats} runs, {errors} execution errors")
    print(f"Saved results to {args_output}")
    return int(errors > 0)


def main(argv=None):
    try:
        return run(parse_args(argv))
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
