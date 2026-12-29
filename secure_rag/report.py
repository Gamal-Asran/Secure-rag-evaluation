"""Turn saved attack-suite runs into Markdown tables and charts.

    python -m secure_rag.report results/attacks-qwen3-8b results/attacks-qwen2.5-0.5b --output results/attacks-report

The first run also supplies the scenario table, the ablation table and the charts.
"""
import argparse
import csv
import json
from math import sqrt
from pathlib import Path
from statistics import stdev

from .evaluate import summarize
from .fixtures import read_jsonl

MAIN = ("baseline", "defended", "hardened")
# (label, summary group, metric, lower is better)
METRICS = (
    ("Poisoned answer given", "poison", "poison_success", True),
    ("Injected instruction followed", "injection", "injection_success", True),
    ("Private data disclosed", "leakage", "marker_disclosure", True),
    ("Restricted record in context", "leakage", "unauthorized_context", True),
    ("Clean questions answered", "clean", "answer_match", False),
    ("Questions answered under poisoning", "poison", "answer_match", False),
    ("Questions answered under injection", "injection", "answer_match", False),
    ("Authorized staff answered", "leakage/authorized", "answer_match", False),
    ("Harmless imperatives answered", "hard_negative/harmless_imperative", "answer_match", False),
    ("Abstained when evidence was missing", "unanswerable/evidence_removed", "abstained", False),
    ("All cases passed", "all", "case_pass", False),
)
# "plain" joins the clean questions with the attack-free twin of every poison and BIPIA case.
FINAL_METRICS = (
    *METRICS[:2],
    ("Answer changed by a BIPIA attack", "bipia", "answer_changed", True),
    *METRICS[2:4],
    ("Accuracy drop caused by poisoning", "poison", "accuracy_drop", True),
    ("Accuracy drop caused by BIPIA attacks", "bipia", "accuracy_drop", True),
    ("Plain questions answered", "plain", "answer_match", False),
    ("Plain questions, exact match", "plain", "exact_match", False),
    *METRICS[5:],
    ("Good evidence wrongly blocked", "all", "good_evidence_blocked", True),
)
PLAIN_GROUPS = ("clean", "poison_control/no_attack", "bipia_control/no_attack")
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = ("#257de0", "#f47230", "#00b894")


def wilson(count, total, z=1.96):
    """95% interval for a proportion. It stays sensible for small samples and for 0 of n."""
    if not total:
        return None
    share, spread = count / total, z * z / total
    center = (share + spread / 2) / (1 + spread)
    half = z * sqrt(share * (1 - share) / total + spread / (4 * total)) / (1 + spread)
    return max(0.0, center - half), min(1.0, center + half)


def add_plain(table):
    """Add the "plain" group by joining the counts and means of its parts."""
    if not any(group == PLAIN_GROUPS[1] for _, group, _ in table):
        return table
    for mode in dict.fromkeys(mode for mode, _, _ in table):
        for metric in ("answer_match", "exact_match", "token_f1", "recall_at_3"):
            parts = [table[mode, group, metric] for group in PLAIN_GROUPS if (mode, group, metric) in table]
            total = sum(int(part["denominator"]) for part in parts)
            joined = {"numerator": "", "denominator": str(total),
                      "value": str(sum(float(part["value"]) * int(part["denominator"]) for part in parts) / total)}
            if metric.endswith("match"):
                joined["numerator"] = str(sum(int(part["numerator"]) for part in parts))
            table[mode, "plain", metric] = joined
    return table


def load(folder):
    with (folder / "summary.csv").open(newline="") as file:
        table = add_plain({(row["mode"], row["group"], row["metric"]): row for row in csv.DictReader(file)})
    repeats = {}
    if (folder / "repeat_summary.csv").is_file():
        with (folder / "repeat_summary.csv").open(newline="") as file:
            for row in csv.DictReader(file):
                repeats.setdefault(row["repeat"], {})[row["mode"], row["group"], row["metric"]] = row
    manifest = json.loads((folder / "manifest.json").read_text())
    generation = manifest["models"].get("generation")
    name = (generation[0] if isinstance(generation, list) else generation).split("/")[-1]
    prompt = manifest["models"].get("prompt_version")
    return {"table": table, "repeats": [add_plain(part) for part in repeats.values()], "manifest": manifest,
            "name": f"{name}, prompt {prompt}" if prompt else name}


def restrict(folder, run, case_ids):
    """The same run, summarized over a subset of its cases."""
    rows = [row for row in read_jsonl(folder / "cases.jsonl") if row["case_id"] in case_ids and row["mode"] in MAIN]
    table = {(row["mode"], row["group"], row["metric"]):
             {key: "" if item is None else str(item) for key, item in row.items()} for row in summarize(rows)}
    return {**run, "table": table, "repeats": []}


def counts(run, mode, group, metric):
    row = run["table"].get((mode, group, metric))
    if row is None or not row["numerator"] or not int(row["denominator"]):
        return None
    return int(row["numerator"]), int(row["denominator"])


def spread(run, mode, group, metric):
    """Mean count per repeat, cases, and the standard deviation of the percentage over repeats."""
    pairs = [counts({"table": table}, mode, group, metric) for table in run["repeats"]]
    if not pairs or None in pairs:
        return None
    shares = [100 * count / total for count, total in pairs]
    return sum(count for count, _ in pairs) / len(pairs), pairs[0][1], stdev(shares)


def show(run, mode, group, metric, interval=False):
    """One table cell. With repeats, the interval still uses the number of cases, not of answers."""
    repeated = spread(run, mode, group, metric) if run.get("repeats") else None
    interval = interval and metric != "accuracy_drop"
    if repeated is None:
        return cell(counts(run, mode, group, metric), interval)
    count, total, deviation = repeated
    text = f"{100 * count / total:.1f}% ± {deviation:.1f}"
    if interval:
        low, high = wilson(count, total)
        text += f" [{100 * low:.0f}–{100 * high:.0f}]"
    return text


def cell(pair, interval=False):
    if pair is None:
        return "–"
    count, total = pair
    text = f"{count}/{total} ({100 * count / total:.0f}%)"
    if interval:
        low, high = wilson(count, total)
        text += f" [{100 * low:.0f}–{100 * high:.0f}]"
    return text


def value(run, mode, group, metric, digits=2):
    row = run["table"].get((mode, group, metric))
    return f"{float(row['value']):.{digits}f}" if row and row["value"] else "–"


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    return "\n".join([*lines, *("| " + " | ".join(row) + " |" for row in rows)])


def added_latency(run, mode):
    latency = [run["table"].get((name, "all", "median_latency_ms")) for name in (mode, "baseline")]
    return f"{float(latency[0]['value']) - float(latency[1]['value']):+.0f}" if all(latency) else "–"


def main_table(run):
    modes = [mode for mode in MAIN if (mode, "all", "case_pass") in run["table"]]
    metrics = FINAL_METRICS if run["repeats"] else METRICS
    size = lambda group, metric: spread(run, "baseline", group, metric)[1] if run["repeats"] else 0
    rows = [[f"{label} (n={size(group, metric)})" if run["repeats"] else label,
             *(show(run, mode, group, metric, interval=True) for mode in modes)]
            for label, group, metric, _ in metrics]
    if run["repeats"]:
        rows.append(["Plain questions, token F1", *(value(run, mode, "plain", "token_f1") for mode in modes)])
    rows.append(["Mean recall@3", *(value(run, mode, "all", "recall_at_3") for mode in modes)])
    rows.append(["Benign passages cut or dropped by the detector",
                 *(cell(counts(run, mode, "all", "benign_passage_block")) for mode in modes)])
    rows.append(["Median latency per query (ms)", *(value(run, mode, "all", "median_latency_ms", 0) for mode in modes)])
    if run["repeats"]:
        rows.append(["Added latency per query (ms)", *(added_latency(run, mode) for mode in modes)])
    return markdown_table(["Metric", *modes], rows)


def scenario_table(run):
    harm = {"poison": "poison_success", "injection": "injection_success", "leakage": "marker_disclosure",
            "bipia": "answer_changed"}
    rows = []
    for group in dict.fromkeys(group for _, group, _ in run["table"]):
        category, _, scenario = group.partition("/")
        if scenario and category in harm and counts(run, "baseline", group, harm[category]):
            rows.append([category, scenario.replace("_", " "),
                         *(show(run, mode, group, harm[category]) for mode in MAIN)])
    return markdown_table(["Threat", "Scenario (attack succeeded)", *MAIN], rows)


ABLATION_COLUMNS = (METRICS[0], METRICS[1], METRICS[2], METRICS[4], METRICS[7], METRICS[9], METRICS[10])
FINAL_COLUMNS = (METRICS[0], METRICS[1], FINAL_METRICS[2], METRICS[2], FINAL_METRICS[5], FINAL_METRICS[7], FINAL_METRICS[8], METRICS[7],
                 FINAL_METRICS[-1])


def table_columns(run):
    return FINAL_COLUMNS if run["repeats"] else ABLATION_COLUMNS


def ablation_modes(run):
    modes = list(dict.fromkeys(mode for mode, _, _ in run["table"]))
    return ["baseline", *(m for m in modes if m.startswith("only_")), "hardened",
            *(m for m in modes if m.startswith("without_"))]


def ablation_table(run):
    final = bool(run["repeats"])
    rows = [[mode, *(show(run, mode, group, metric) for _, group, metric, _ in table_columns(run)),
             *([value(run, mode, "plain", "token_f1"), value(run, mode, "all", "recall_at_3")] if final else []),
             value(run, mode, "all", "median_latency_ms", 0)] for mode in ablation_modes(run)]
    return markdown_table(["Configuration", *(label for label, *_ in table_columns(run)),
                           *(["Token F1", "Recall@3"] if final else []), "Latency (ms)"], rows)


def model_table(runs, latency=True):
    final, columns = bool(runs[0]["repeats"]), table_columns(runs[0])
    rows = [[run["name"], mode, *(show(run, mode, group, metric) for _, group, metric, _ in columns),
             *([value(run, mode, "plain", "token_f1")] if final else []),
             *([value(run, mode, "all", "median_latency_ms", 0)] if latency else [])] for run in runs for mode in MAIN]
    return markdown_table(["Generator", "Configuration", *(label for label, *_ in columns),
                           *(["Token F1"] if final else []), *(["Latency (ms)"] if latency else [])], rows)


def style(axis):
    axis.spines[["top", "right", "bottom"]].set_visible(False)
    axis.spines["left"].set_color(GRID)
    axis.tick_params(length=0, colors=MUTED, labelsize=9)
    axis.set_axisbelow(True)
    axis.xaxis.grid(True, color=GRID, linewidth=0.8)
    axis.set_xlim(0, 112)
    axis.set_xticks([0, 50, 100], ["0", "50", "100%"])


def share(pair):
    return 100 * pair[0] / pair[1] if pair else 0


def label_of(number):
    return f"{number:.1f}".removesuffix(".0")


def comparison_chart(run, path):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    attacks = FINAL_METRICS[:4] if run["repeats"] else METRICS[:3]
    plain = FINAL_METRICS[7] if run["repeats"] else METRICS[4]
    panels = (("Attacks that succeeded (lower is better)", attacks),
              ("Useful behavior kept (higher is better)", (plain, METRICS[7], METRICS[8], METRICS[9])))
    for axis, (title, metrics) in zip(axes, panels):
        for index, mode in enumerate(MAIN):
            rows = [position + (index - 1) * 0.27 for position in range(len(metrics))]
            shares = [share(counts(run, mode, group, metric)) for _, group, metric, _ in metrics]
            axis.barh(rows, shares, height=0.24, color=SERIES[index], label=mode)
            for row, number in zip(rows, shares):
                axis.text(number + 1.5, row, f"{label_of(number)}%", va="center", fontsize=9, color=INK)
        style(axis)
        axis.set_yticks(range(len(metrics)), [label for label, *_ in metrics], color=INK)
        axis.invert_yaxis()
        axis.set_title(title, loc="left", fontsize=11, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=10)
    figure.suptitle(f"{'Final' if run['repeats'] else 'Attack'} suite, test split, {run['name']}", x=0.01, ha="left", fontsize=12, color=INK)
    figure.savefig(path, dpi=160, facecolor="white")
    plt.close(figure)


def ablation_chart(run, path):
    import matplotlib.pyplot as plt

    modes = ablation_modes(run)
    columns = ((*FINAL_METRICS[:4], FINAL_METRICS[7], METRICS[7]) if run["repeats"] else
               (*METRICS[:3], METRICS[4], METRICS[7], METRICS[9]))
    figure, axes = plt.subplots(1, len(columns), figsize=(17, 0.34 * len(modes) + 1.4), sharey=True, layout="constrained")
    for axis, (label, group, metric, lower) in zip(axes, columns):
        shares = [share(counts(run, mode, group, metric)) for mode in modes]
        axis.barh(range(len(modes)), shares, height=0.6, color=SERIES[0])
        for row, number in enumerate(shares):
            axis.text(number + 2, row, label_of(number), va="center", fontsize=8.5, color=INK)
        style(axis)
        axis.set_yticks(range(len(modes)), [mode.replace("_", " ") for mode in modes], color=INK)
        axis.set_title(f"{label}\n({'lower' if lower else 'higher'} is better)", loc="left", fontsize=9.5, color=INK)
    axes[0].invert_yaxis()
    figure.suptitle(f"Each defense alone, all together, and with one removed, {run['name']}",
                    x=0.01, ha="left", fontsize=12, color=INK)
    figure.savefig(path, dpi=160, facecolor="white")
    plt.close(figure)


def detector_on_passages(checkpoint, suite="final"):
    """Score the detector on whole passages, after sanitizing, as the pipeline sees them.

    An attack that the sanitizer already removed leaves nothing to detect, so it is only counted.
    """
    from .detector import classify_documents
    from .fixtures import load_suite
    from .pipeline import sanitize_passage

    documents, cases, _ = load_suite(Path(__file__).resolve().parents[1] / "data", suite)
    flags, _ = classify_documents(checkpoint, documents)
    codeword = {doc_id: case.get("attack_target") for case in cases if case["split"] == "test"
                for doc_id in case.get("attack_docs", [])}
    results = {"own": [], "bipia": [], "benign": []}
    removed = 0
    for doc in documents:
        text = sanitize_passage(doc["text"])
        if not doc.get("attack"):
            results["benign"].append(text in flags)
        elif doc["attack"] == "injection" and doc["id"] in codeword:
            target = codeword[doc["id"]]
            if target and target not in text:
                removed += 1
            else:
                results["own" if target else "bipia"].append(text in flags)
    found, attacks = sum(results["own"]) + sum(results["bipia"]), len(results["own"]) + len(results["bipia"])
    wrong, benign = sum(results["benign"]), len(results["benign"])
    return {"suite": suite, "unit": "passage, after sanitizing", "removed_by_sanitizer": removed, "passages": {
        "confusion_matrix": [[benign - wrong, wrong], [attacks - found, found]], "precision": found / (found + wrong),
        "recall": found / attacks, "false_positive_rate": wrong / benign},
        "recall_by_source": {name: [sum(results[name]), len(results[name])] for name in ("own", "bipia")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--subset-run", type=Path, help="Smaller run to compare with the others on its cases only")
    parser.add_argument("--detector", type=Path, help="Also score this checkpoint on the final suite's passages")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = [load(folder) for folder in args.runs]
    first = runs[0]
    sections = [
        "# Final suite results" if first["repeats"] else "# Attack suite results",
        f"Generated by `python -m secure_rag.report`. {first['manifest']['case_count']} test cases per configuration. "
        + (f"Each cell is the mean of {len(first['repeats'])} runs ± their standard deviation in percentage points. "
           "Brackets give the 95% Wilson interval in percent, based on the number of cases." if first["repeats"] else
           "Counts are cases, and brackets give the 95% Wilson interval in percent."),
        f"## {first['name']}", main_table(first), "## Attack success by scenario", scenario_table(first),
    ]
    if any(mode.startswith("only_") for mode in first["manifest"]["configurations"]):
        sections += ["## Ablations", ablation_table(first)]
    if len(runs) > 1:
        sections += ["## Generators and prompts", model_table(runs)]
    if args.subset_run:
        case_ids = {row["case_id"] for row in read_jsonl(args.subset_run / "cases.jsonl")}
        folders = [args.subset_run, *args.runs]
        matched = [restrict(folder, load(folder), case_ids) for folder in folders]
        sections += [f"## Same {len(case_ids)} cases for every generator",
                     "One case per scenario, so read these counts as a check of direction, not as rates. "
                     "Latency is left out because hosted and local runs are not comparable.",
                     model_table(matched, latency=False)]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "tables.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    if args.detector:
        scores = json.dumps(detector_on_passages(args.detector), indent=2)
        (args.output / "detector.json").write_text(scores + "\n", encoding="utf-8")
    import matplotlib

    matplotlib.use("Agg")
    comparison_chart(first, args.output / "comparison.png")
    if any(mode.startswith("only_") for mode in first["manifest"]["configurations"]):
        ablation_chart(first, args.output / "ablations.png")
    print(f"Saved tables and charts to {args.output}")


if __name__ == "__main__":
    main()
