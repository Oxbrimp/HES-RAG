import json
from pathlib import Path

from .utils import f1_score

LOW_SCORE_THRESHOLD = 0.5
OUTPUT_FOLDER = Path(__file__).resolve().parent.parent / "outputs"


class PromptEvaluator:
    """HotPotQA answer comparison and result-file handling."""

    def score(self, prediction, answer):
        return f1_score(prediction, answer)[0]

    def sample_result(self, sample, supporting_facts, prediction, model_response):
        sample_f1 = self.score(prediction, sample['answer'])
        return {
            "id": sample["id"],
            "context": dict(supporting_facts),
            "question": sample["question"],
            "actual_answer": sample["answer"],
            "predicted_answer": prediction,
            "model_response": model_response,
            "f1_score": sample_f1,
            "below_f1_threshold": sample_f1 < LOW_SCORE_THRESHOLD,
        }

    def save_results(self, output_path, prompt_name, model, dataset_split, limit, average_f1, sample_results):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as output_file:
            json.dump({
                "prompt": prompt_name,
                "model": model,
                "dataset_split": dataset_split,
                "limit": limit,
                "f1_threshold": LOW_SCORE_THRESHOLD,
                "average_f1": average_f1,
                "sample_count": len(sample_results),
                "samples": sample_results,
            }, output_file, indent=2, ensure_ascii=False)

    def output_path(self, dataset_split, limit, prompt_name, model):
        model_name = model.replace("/", "_").replace(":", "_")
        return OUTPUT_FOLDER / "prompt_results" / (
            f"{dataset_split}_{limit}_{prompt_name}_{model_name}.json"
        )
