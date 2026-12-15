import json
from pathlib import Path


OUTPUT_FOLDER = Path(__file__).resolve().parents[2] / "outputs"


class SufficiencyEvaluator:
    """Compares sufficiency decisions with labels and saves sample results."""

    def score(self, prediction, answer):
        return prediction == answer

    def sample_result(self, sample, evidence, decision, query, model_response,
                      parse_error=None, prompt_text=None, few_shot_examples=None,
                      api_metadata=None):
        result = {
            "id": sample["id"],
            "context_category": sample["context_category"],
            "question": sample["question"],
            "evidence": evidence,
            "actual_sufficiency": sample["answer"],
            "predicted_sufficiency": decision,
            "retrieval_query": query,
            "model_response": model_response,
            "prompt_text": prompt_text,
            "few_shot_examples": few_shot_examples or [],
            "api_metadata": api_metadata or {},
        }
        if parse_error:
            result["parse_error"] = parse_error
        return result

    def output_path(self, dataset_split, limit, model, run_id):
        model_name = model.replace("/", "_").replace(":", "_")
        return OUTPUT_FOLDER / "sufficiency_results" / (
            f"{dataset_split}_{limit}_{model_name}_{run_id}.json"
        )

    def save_results(self, output_path, dataset_split, limit, model, accuracy, samples,
                     dataset="JAMM032/hotpotqa-sufficiency", run_metadata=None):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as output_file:
            json.dump({
                **(run_metadata or {}),
                "dataset": dataset,
                "dataset_split": dataset_split,
                "limit": limit,
                "model": model,
                "accuracy": accuracy,
                "sample_count": len(samples),
                "samples": samples,
            }, output_file, indent=2, ensure_ascii=False)
