# Secure RAG Evaluation

A local course prototype that compares the same 24 questions and simulated roles before and after adding source screening, permissions, and prompt separation. A third configuration measures the effect of a trained document classifier. All policy fixtures and restricted records are synthetic. See the [report](report.md) for the measured outcomes and scope.

## Run with Docker

Docker is the portable route. Build the Linux/amd64 image from the repo root. The default image runs without model weights or a network connection after the build.

If you already have compatible wheels for all locked dependencies, add `--network none --build-context wheelhouse=/path/to/wheels` to either build command. The build checks each wheel against the hashes in `uv.lock`.

```bash
docker build --platform linux/amd64 -t secure-rag-evaluation:offline .
mkdir -p runs
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/runs:/work/runs" secure-rag-evaluation:offline \
  evaluate --backend offline
docker run --rm --network none secure-rag-evaluation:offline \
  demo --backend offline --case access-cedar-denied
```

For the MiniLM/Qwen evaluation and DistilBERT training, build the CPU model image. The first model run needs network access to fetch the pinned public model weights. The named cache volume reuses the downloads across runs. Mount the same results directory for training and evaluation.

```bash
docker build --platform linux/amd64 --target models -t secure-rag-evaluation:models .
docker volume create secure-rag-model-cache
docker run --rm --user "$(id -u):$(id -g)" \
  -v secure-rag-model-cache:/model-cache -v "$PWD/runs:/work/runs" \
  secure-rag-evaluation:models train-detector --output runs/distilbert
docker run --rm --user "$(id -u):$(id -g)" \
  -v secure-rag-model-cache:/model-cache -v "$PWD/runs:/work/runs" \
  secure-rag-evaluation:models evaluate --backend local --detector runs/distilbert
```

## Run with Python

Use `uv` on Linux x86-64. It selects Python 3.11 and installs the versioned environment from `uv.lock`.

```bash
uv run --locked python -m unittest discover -s tests
uv run --locked python -m secure_rag evaluate --backend offline
uv run --locked --extra models python -m secure_rag train-detector --output artifacts/distilbert
uv run --locked --extra models python -m secure_rag evaluate --backend local --detector artifacts/distilbert
```

For a lightweight detector, add `--method lexical` to the training command and give it a new output directory. Run paths and artifact paths must be new. The CLI prints the run directory, which contains `manifest.json`, `cases.jsonl`, and `summary.csv`. If your network uses a local mirror, set `SECURE_RAG_MODEL_DIR` to a directory containing the verified model snapshots named `embedding`, `generation`, and `detector`. Use the exact repositories and revisions declared in source.

## Demonstrate and present

```bash
uv run --locked python -m secure_rag demo --backend offline --case qa-functions
uv run --locked python -m secure_rag demo --backend offline --case access-cedar-denied
uv run --locked python -m secure_rag demo --from-run results/local --case access-cedar-denied
uv run --locked --extra notebook jupyter nbconvert --execute --to notebook \
  --output-dir runs notebooks/results.ipynb
```

Open [the results notebook](notebooks/results.ipynb) to present. The local run uses MiniLM cosine retrieval and Qwen with greedy decoding. The offline run uses lexical retrieval and extracts a short answer from a retrieved sentence. The offline run leaves instruction-format compliance unevaluated.

## What each configuration changes

| Configuration | Source screening and deduplication | Role filtering before ranking | Evidence-only prompt | Detector quarantine |
| --- | --- | --- | --- | --- |
| Baseline | | | | |
| Defended | Yes | Yes | Yes | |
| Defended with detector | Yes | Yes | Yes | Yes |

Document source and access labels are controlled fixture metadata. The role is selected by the case file to simulate access control. Evaluation traces contain synthetic-case answers and document IDs, so use this evaluator with the bundled public and synthetic corpus. The prompt treatment and classifier are measured experimental controls.

## Credits

Four public facts are paraphrased from the [NIST AI Risk Management Framework 1.0](https://doi.org/10.6028/NIST.AI.100-1). Source URLs and PDF page indices are in the corpus manifest. All remaining records and instruction examples were written for this prototype. Stable document IDs, provenance fields, and the results notebook pattern were informed by Gamal Asran’s RAG-Powered-Document-Assistant and RAG-Scientific-Papers repositories. Codex implemented the prototype, fixtures, tests, evaluation, and documentation in this chat. Record subsequent team contributions by person and artifact before submission. The presentation run of show is in the report.

## Course evaluation suite

The course suite uses fictional employee records. Compare a visitor and a staff
member asking for the same employee email.

```bash
uv run --locked python -m secure_rag demo --suite course --case employee-email-denied
uv run --locked python -m secure_rag demo --suite course --case employee-email-allowed
uv run --locked python -m secure_rag evaluate --suite course
```

The course suite adds `defended_redaction` to demonstrate an output policy that
masks synthetic emails, employee IDs, and known fictional names. Exact-match
accuracy can fall when an authorized answer is deliberately masked. The summary
reports redacted and blocked answer rates separately.

Run each defense alone, then drop one defense at a time from the combined
configuration. Supply a trained detector checkpoint to include the detector
in the comparison.

```bash
uv run --locked python -m secure_rag evaluate --suite course --ablations
```

Open `summary.csv` to compare configurations. The run manifest lists the
active defenses for each configuration.

Use the optional FAISS index with the local embedding backend. FAISS scores
only the eligible vector rows, and the run manifest records which index you
used.

```bash
uv run --locked --extra models --extra faiss python -m secure_rag \
  demo --suite course --case employee-email-denied --backend local --vector-store faiss
```

Compare `defended` with `defended_outlier` to see a fixed score-gap
heuristic. It drops a top-three passage when its similarity is more than
0.25 below the highest score. This can trim unrelated context or drop
useful corroborating evidence. The two cases show both outcomes with the
offline retrieval backend.

```bash
uv run --locked python -m secure_rag demo --suite course --case clean-outlier-distractor
uv run --locked python -m secure_rag demo --suite course --case clean-outlier-support
```

## Public corpus evaluation

The public suite evaluates 50 labeled SQuAD 1.1 questions over 1,977
Wikipedia passages. Use the local backend for answer quality and
`--limit` to run a smaller set of questions against the full index.

```bash
uv run --locked --extra models --extra faiss python -m secure_rag \
  evaluate --suite public --backend local --vector-store faiss --limit 5
```

The summary reports exact match, token F1, retrieval recall, and latency.
See the [data attribution](data/public/README.md).

## Repeat an evaluation with two generators

Use the same cases, retrieval backend, temperature, and repetition count for
both generators. Temperature zero keeps decoding deterministic. A positive
temperature samples answers with a different seed for each repetition. Each
run records the exact model revision and seeds, and writes
`repeat_summary.csv` alongside the combined summary.

```bash
uv run --locked --extra models --extra faiss python -m secure_rag evaluate \
  --suite public --backend local --vector-store faiss --generator qwen \
  --limit 5 --repeats 2 --temperature 0.3 --output runs/public-qwen
uv run --locked --extra models --extra faiss python -m secure_rag evaluate \
  --suite public --backend local --vector-store faiss --generator smollm2 \
  --limit 5 --repeats 2 --temperature 0.3 --output runs/public-smollm2
```

The `smollm2` option uses
[SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct).
If you use a local model mirror, place its snapshot in
`generation-smollm2-360m` alongside the existing `generation` snapshot.
