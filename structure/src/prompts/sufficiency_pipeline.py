import argparse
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

        for i, (sample, evidence) in enumerate(
            self.sample_provider.get_samples(dataset_split, limit), start=1
        ):
            decision, query, model_response = self.prompt_handler.ask_model(
                sample["question"], evidence
            )
            correct_count += self.evaluator.score(decision, sample["answer"])
            sample_results.append(self.evaluator.sample_result(
                sample, evidence, decision, query, model_response
            ))
            print(
                f"[{i}/{limit}] {sample['answer']} | {decision}"
            )

        accuracy = correct_count / len(sample_results) if sample_results else 0
        print(f'Sufficiency accuracy: {accuracy}')

        output_path = self.evaluator.output_path(
            dataset_split, limit, self.client.model
        )
        self.evaluator.save_results(
            output_path, dataset_split, limit, self.client.model,
            accuracy, sample_results, dataset=self.dataset_name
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
