import argparse
from datetime import datetime, timezone
import json
import time
from ..llm_client import LLMClient, MODELS
from ..sample_provider import HotPotSampleProvider, JsonlPromptSampleProvider
from .handler import PromptHandler
from .evaluator import PromptEvaluator

class PromptPipeline:

    def __init__(self, llm_client: LLMClient, examples: int = 3, sample_provider=None,
                 prompt_handler=None, evaluator=None):
        self.client: LLMClient = llm_client
        self.sample_provider = sample_provider or HotPotSampleProvider()
        self.prompt_handler = prompt_handler or PromptHandler(
            llm_client, getattr(self.sample_provider, "data_loader", None), examples,
            exclude_ids=getattr(self.sample_provider, "sample_ids", set()),
            example_records=getattr(self.sample_provider, "few_shot_examples", None),
        )
        self.evaluator = evaluator or PromptEvaluator()

    def run(self, dataset_split: str, limit=10, prompt_names=None):
        sample_size = self.sample_provider.get_sample_count(dataset_split, limit)
        run_started = datetime.now(timezone.utc)
        run_id = run_started.strftime("%Y%m%dT%H%M%S%fZ")
        templates = self.prompt_handler.load_prompts()
        if prompt_names:
            missing = set(prompt_names) - set(templates)
            if missing:
                raise ValueError(f"Unknown prompt template(s): {', '.join(sorted(missing))}")
            templates = {
                name: template for name, template in templates.items()
                if name in prompt_names
            }

        for prompt_name, template in templates.items():
            print(f'Running prompt template: {prompt_name}')
            sample_results = []
            few_shot_ids = getattr(self.prompt_handler, "example_ids", [])
            output_path = self.evaluator.output_path(
                dataset_split, limit, prompt_name, self.client.model, run_id,
                context_key=getattr(self.sample_provider, "context_key", None),
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_path = output_path.with_suffix(".jsonl")
            template_started = time.perf_counter()
            run_metadata = {
                "run_id": run_id,
                "run_status": "in_progress",
                "run_started_at": run_started.isoformat(),
                "dataset_split": dataset_split,
                "input_file": str(getattr(self.sample_provider, "input_file", "")) or None,
                "context_key": getattr(self.sample_provider, "context_key", None),
                "limit": limit,
                "requested_sample_count": sample_size,
                "model": self.client.model,
                "prompt_template": template,
                "prompt_template_name": prompt_name,
                "few_shot_example_ids": few_shot_ids if "{examples}" in template else [],
                "few_shot_seed": 42 if "{examples}" in template else None,
                "generation_settings": {
                    "temperature": "provider default (omitted from request)",
                    "max_tokens": "provider default (omitted from request)",
                    "top_p": "provider default (omitted from request)",
                    "max_retries": getattr(self.client, "max_retries", None),
                    "base_url": getattr(self.client, "base_url", None),
                },
                "checkpoint_file": checkpoint_path.name,
            }

            with checkpoint_path.open("w", encoding="utf-8") as checkpoint:
                checkpoint.write(json.dumps({"event": "run_metadata", **run_metadata}, ensure_ascii=False) + "\n")
                checkpoint.flush()
                for i, (sample, supporting_facts) in enumerate(
                    self.sample_provider.get_samples(dataset_split, limit), start=1
                ):
                    generation = self.prompt_handler.ask_model(
                        sample["question"], supporting_facts, template
                    )
                    result = self.evaluator.sample_result(
                        sample, supporting_facts, generation
                    )
                    sample_results.append(result)
                    checkpoint.write(json.dumps(
                        {"event": "sample_result", **result}, ensure_ascii=False
                    ) + "\n")
                    checkpoint.flush()
                    print(
                        f"[{i}/{sample_size}] "
                        f"{sample['answer']} | {generation['prediction']}"
                    )

            average_f1 = (
                sum(result["f1_score"] for result in sample_results) / len(sample_results)
                if sample_results else 0
            )
            average_em = (
                sum(result["exact_match"] for result in sample_results) / len(sample_results)
                if sample_results else 0
            )
            run_metadata.update({
                "run_status": "complete",
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": round(time.perf_counter() - template_started, 3),
            })
            with checkpoint_path.open("a", encoding="utf-8") as checkpoint:
                checkpoint.write(json.dumps({
                    "event": "run_complete",
                    "run_id": run_id,
                    "run_status": "complete",
                    "sample_count": len(sample_results),
                    "average_f1": average_f1,
                    "average_exact_match": average_em,
                    "completed_at": run_metadata["completed_at"],
                    "elapsed_seconds": run_metadata["elapsed_seconds"],
                }, ensure_ascii=False) + "\n")
                checkpoint.flush()
            self.evaluator.save_results(
                output_path, prompt_name, self.client.model, dataset_split,
                limit, average_f1, average_em, sample_results, run_metadata
            )
            print(f'{prompt_name} average F1: {average_f1}; EM: {average_em}')
            print(f'Saved {len(sample_results)} samples to {output_path}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', '-m', default='groq', required=False,
                        help='choose the model to generate the answer')
    parser.add_argument('--dataset', '-d', default='validation', choices=['train','validation'], required=False,
                        help='choose the dataset (either train or validation)')  
    parser.add_argument('--limit', '-l', default=10, required=False, type=int,
                        help='number of samples to run')  
    parser.add_argument('--input-file', help='JSONL with precomputed question contexts')
    parser.add_argument('--context-key', choices=['hybrid_rrf', 'hes', 'gold'], default='hybrid_rrf',
                        help='retrieved context to use from --input-file')
    parser.add_argument('--prompt', choices=['few-shot', 'zero-shot', 'zero-shot-cot'],
                        action='append', help='run only the selected prompt template; repeat to select multiple')
    args = parser.parse_args()
    llm = LLMClient(**MODELS[args.model])
    provider = (
        JsonlPromptSampleProvider(args.input_file, args.context_key)
        if args.input_file else HotPotSampleProvider()
    )
    p = PromptPipeline(llm_client=llm, sample_provider=provider)
    split_name = 'report_holdout_seed142' if args.input_file else args.dataset
    p.run(split_name, args.limit, prompt_names=args.prompt)
