import argparse
from datetime import datetime, timezone
import json
import time
from typing import Literal

from ..llm_client import LLMClient, MODELS
from ..sample_provider import HFSufficiencySampleProvider, JsonlSufficiencySampleProvider
from .handler import SufficiencyPromptHandler, TEMPLATES_DIR
from .sufficiency_evaluator import SufficiencyEvaluator


class SufficiencyPipeline:
    """Runs sufficiency decisions and records queries for insufficient cases."""

    def __init__(self, llm_client, sample_provider=None,
                 prompt_handler=None, evaluator=None, examples=3):
        self.client = llm_client
        self.sample_provider = sample_provider or HFSufficiencySampleProvider()
        self.dataset_name = getattr(
            self.sample_provider, "dataset_id", "JAMM032/hotpotqa-sufficiency"
        )
        if prompt_handler is None:
            training_examples = (
                list(self.sample_provider.get_samples("train", examples))
                if examples else []
            )
            prompt_handler = SufficiencyPromptHandler(
                llm_client, examples=training_examples
            )
        self.prompt_handler = prompt_handler
        self.evaluator = evaluator or SufficiencyEvaluator()

    def run(self, dataset_split: Literal['train', 'validation'] = 'validation', limit=10):
        sample_results = []
        correct_count = 0
        run_started_perf = time.perf_counter()
        started_at = datetime.now(timezone.utc)
        run_id = started_at.strftime("%Y%m%dT%H%M%S%fZ")
        output_path = self.evaluator.output_path(
            dataset_split, limit, self.client.model, run_id
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path = output_path.with_suffix(".jsonl")
        run_metadata = {
            "run_id": run_id,
            "run_status": "in_progress",
            "run_started_at": started_at.isoformat(),
            "dataset": self.dataset_name,
            "dataset_split": dataset_split,
            "input_file": str(getattr(self.sample_provider, "input_file", "")) or None,
            "limit": limit,
            "model": self.client.model,
            "checkpoint_file": checkpoint_path.name,
        }

        with checkpoint_path.open("w", encoding="utf-8") as checkpoint:
            checkpoint.write(json.dumps(
                {"event": "run_metadata", **run_metadata}, ensure_ascii=False
            ) + "\n")
            checkpoint.flush()
            for i, (sample, evidence) in enumerate(
                self.sample_provider.get_samples(dataset_split, limit), start=1
            ):
                try:
                    decision, query, model_response, parse_error = self.prompt_handler.ask_model(
                        sample["question"], evidence
                    )
                except Exception as error:
                    checkpoint.write(json.dumps({
                        "event": "request_error",
                        "id": sample["id"],
                        "error": f"{type(error).__name__}: {error}",
                    }, ensure_ascii=False) + "\n")
                    checkpoint.flush()
                    raise
                correct_count += self.evaluator.score(decision, sample["answer"])
                result = self.evaluator.sample_result(
                    sample, evidence, decision, query, model_response, parse_error
                )
                sample_results.append(result)
                checkpoint.write(json.dumps(
                    {"event": "sample_result", **result}, ensure_ascii=False
                ) + "\n")
                checkpoint.flush()
                print(f"[{i}/{limit}] {sample['answer']} | {decision}")

        accuracy = correct_count / len(sample_results) if sample_results else 0
        print(f'Sufficiency accuracy: {accuracy}')

        run_metadata.update({
            "run_status": "complete",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(time.perf_counter() - run_started_perf, 3),
        })
        with checkpoint_path.open("a", encoding="utf-8") as checkpoint:
            checkpoint.write(json.dumps({
                "event": "run_complete",
                "run_id": run_id,
                "run_status": "complete",
                "sample_count": len(sample_results),
                "accuracy": accuracy,
                "completed_at": run_metadata["completed_at"],
            }, ensure_ascii=False) + "\n")
            checkpoint.flush()
        self.evaluator.save_results(
            output_path, dataset_split, limit, self.client.model,
            accuracy, sample_results, dataset=self.dataset_name,
            run_metadata=run_metadata,
        )
        print(f'Saved {len(sample_results)} samples to {output_path}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', '-m', default='groq', choices=MODELS,
                        help='choose the model to decide evidence sufficiency')
    parser.add_argument('--dataset', '-d', default='validation',
                        choices=['train', 'validation'],
                        help='choose the dataset split to run')
    parser.add_argument('--limit', '-l', default=10, type=int,
                        help='number of sufficiency examples to run')
    parser.add_argument('--input-file', help='JSONL with locally generated sufficiency variants')
    args = parser.parse_args()

    llm = LLMClient(**MODELS[args.model])
    if args.input_file:
        provider = JsonlSufficiencySampleProvider(args.input_file)
        handler = SufficiencyPromptHandler(
            llm, template_path=TEMPLATES_DIR / "sufficiency" / "sufficiency.txt",
            examples=[],
        )
        pipeline = SufficiencyPipeline(
            llm, sample_provider=provider, prompt_handler=handler
        )
        pipeline.run("report_holdout_seed142", args.limit)
    else:
        SufficiencyPipeline(llm).run(args.dataset, args.limit)
