import csv
import json
from pathlib import Path


RESULTS_DIR = Path(__file__).resolve().parents[2] / "outputs" / "prompt_results"
OUTPUT_PATH = Path(__file__).resolve().parents[2] / "outputs" / "prompt_evaluation" / "prompt_performance_table.csv"

RUNS = [
    ("Few-shot", "gold", "few-shot"),
    ("Zero-shot", "gold", "zero-shot"),
    ("Zero-shot CoT", "gold", "zero-shot-cot"),
    ("Few-shot", "hes", "few-shot"),
]


def load_scores(context, prompt):
    pattern = f"report_holdout_*_{context}_{prompt}_*.json"
    paths = sorted(RESULTS_DIR.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No result found for {context} {prompt} in {RESULTS_DIR}")

    result = json.loads(paths[-1].read_text(encoding="utf-8"))
    samples = result["samples"]
    return (
        sum(sample["exact_match"] for sample in samples) / len(samples),
        sum(sample["f1_score"] for sample in samples) / len(samples),
    )


def main():
    rows = []
    for label, context, prompt in RUNS:
        em, f1 = load_scores(context, prompt)
        rows.append({"run": label, "context_type": context, "EM": f'{em:.4f}', "F1": f'{f1:.4f}'})

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["run", "context_type", "EM", "F1",])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved prompt performance table to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
