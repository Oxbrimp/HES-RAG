import json
from pathlib import Path

from ..utils import exact_match_score, f1_score

LOW_SCORE_THRESHOLD = 0.5
OUTPUT_FOLDER = Path(__file__).resolve().parents[2] / "outputs"


class PromptEvaluator:
    """HotPotQA answer comparison and result-file handling."""

    def score(self, prediction, answer):
        return f1_score(prediction, answer)[0]

    def sample_result(self, sample, supporting_facts, generation):
        prediction = generation["prediction"]
        model_response = generation["model_response"]
        sample_f1 = self.score(prediction, sample['answer'])
        return {
            "id": sample["id"],
            "context": supporting_facts,
            "question": sample["question"],
            "actual_answer": sample["answer"],
            "predicted_answer": prediction,
            "model_response": model_response,
            "prompt_text": generation["prompt_text"],
            "few_shot_examples": generation["few_shot_examples"],
            "api_metadata": generation["api_metadata"],
            "exact_match": exact_match_score(prediction, sample["answer"]),
            "f1_score": sample_f1,
            "below_f1_threshold": sample_f1 < LOW_SCORE_THRESHOLD,
        }

    def save_results(self, output_path, prompt_name, model, dataset_split, limit,
                     average_f1, average_em, sample_results, run_metadata):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as output_file:
            json.dump({
                **run_metadata,
                "prompt": prompt_name,
                "prompt_template": run_metadata["prompt_template"],
                "model": model,
                "dataset_split": dataset_split,
                "limit": limit,
                "f1_threshold": LOW_SCORE_THRESHOLD,
                "average_f1": average_f1,
                "average_exact_match": average_em,
                "sample_count": len(sample_results),
                "samples": sample_results,
            }, output_file, indent=2, ensure_ascii=False)

    def output_path(self, dataset_split, limit, prompt_name, model, run_id,
                    context_key=None):
        model_name = model.replace("/", "_").replace(":", "_")
        context_prefix = f"{context_key}_" if context_key else ""
        return OUTPUT_FOLDER / "prompt_results" / (
            f"{dataset_split}_{limit}_{context_prefix}{prompt_name}_{model_name}_{run_id}.json"
        )
