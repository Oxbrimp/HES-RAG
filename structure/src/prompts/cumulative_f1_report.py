import csv
import json
import math
import os
import tempfile
from pathlib import Path

# keep matplotlib's cache in a temp folder so it doesn't complain about permissions
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "nlp-cw-matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROMPTS = ["few-shot", "zero-shot", "zero-shot-cot"]
LABELS = {"few-shot": "Few-shot", "zero-shot": "Zero-shot", "zero-shot-cot": "Zero-shot CoT"}
TABLE_POINTS = [25, 50, 75, 100]
GRAPH_POINTS = list(range(5, 101, 5))
RESULTS_DIR = Path(__file__).resolve().parents[2] / "outputs" / "prompt_results"
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "gold_prompt_eval"


def is_valid(result, prompt):
    samples = result.get("samples")
    expected = result.get("requested_sample_count", result.get("sample_count"))
    return (
        result.get("run_status") == "complete"
        and result.get("context_key") == "gold"
        and prompt in PROMPTS
        and isinstance(samples, list)
        and result.get("filter") is None
        and len(samples) == expected
    )


def load_runs(folder):
    runs = {}
    for path in folder.glob("*.json"):
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        prompt = result.get("prompt_template_name", result.get("prompt"))
        run_id = result.get("run_id")
        if run_id and is_valid(result, prompt):
            runs.setdefault(run_id, {})[prompt] = result["samples"]
    return runs


def cumulative_f1(samples, percents):
    if len(samples) < 4:
        raise ValueError("Need at least four samples to calculate quarter checkpoints.")

    scores = [float(s["f1_score"]) for s in samples]
    results = []
    for percent in percents:
        count = math.ceil(len(scores) * percent / 100)
        results.append((percent, count, sum(scores[:count]) / count))
    return results


def main():
    runs = load_runs(RESULTS_DIR)

    # runs that have results for all three prompts
    complete_ids = [rid for rid, found in runs.items() if all(p in found for p in PROMPTS)]

    if not complete_ids:
        raise ValueError("No common completed gold-context run found for all three prompts.")
    run_id = max(complete_ids)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    name = f"gold_cumulative_f1_{run_id}"
    csv_path = OUTPUT_DIR / f"{name}.csv"
    png_path = OUTPUT_DIR / f"{name}.png"

    # table (25% steps) and graph (5% steps) data
    rows = []
    graph_data = {}
    for prompt in PROMPTS:
        samples = runs[run_id][prompt]
        for percent, count, mean_f1 in cumulative_f1(samples, TABLE_POINTS):
            rows.append({
                "run_id": run_id,
                "context_key": "gold",
                "prompt": prompt,
                "checkpoint_percent": percent,
                "samples_included": count,
                "cumulative_average_f1": mean_f1,
            })
        graph_data[prompt] = cumulative_f1(samples, GRAPH_POINTS)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # plot
    fig, ax = plt.subplots(figsize=(8, 5))
    for prompt in PROMPTS:
        xs = [p[0] for p in graph_data[prompt]]
        ys = [p[2] for p in graph_data[prompt]]
        ax.plot(xs, ys, marker="o", markersize=3, linewidth=1.8, label=LABELS[prompt])

    ax.set_title("Cumulative average F1 by prompt (gold context)")
    ax.set_xlabel("Samples processed (%)")
    ax.set_ylabel("Cumulative average F1")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1)
    ax.set_xticks(range(0, 101, 10))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(png_path, dpi=200)
    plt.close(fig)

    print(f"Run: {run_id}")
    print(f"Graph (5% checkpoints): {png_path}")
    print(f"Table (25% checkpoints): {csv_path}")


if __name__ == "__main__":
    main()
