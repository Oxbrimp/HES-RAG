import argparse
from typing import Literal
from .llm_client import LLMClient, MODELS
from .prompt_handler import PromptHandler
from .prompt_evaluator import PromptEvaluator
from .sample_provider import HotPotSampleProvider

class PromptPipeline:

    def __init__(self, llm_client: LLMClient, examples: int = 3, sample_provider=None,
                 prompt_handler=None, evaluator=None):
        self.client: LLMClient = llm_client
        self.sample_provider = sample_provider or HotPotSampleProvider()
        self.prompt_handler = prompt_handler or PromptHandler(
            llm_client, self.sample_provider.data_loader, examples
        )
        self.evaluator = evaluator or PromptEvaluator()

    def run(self, dataset_split: Literal['train', 'validation'], limit=10):

        sample_size = self.sample_provider.get_sample_count(dataset_split, limit)

        for prompt_name, template in self.prompt_handler.load_prompts().items():
            print(f'Running prompt template: {prompt_name}')
            predictions = {}
            correct_answers = {}
            sample_results = []

            for i, (sample, supporting_facts) in enumerate(
                self.sample_provider.get_samples(dataset_split, limit)
            ):
                
                prediction, model_response = self.prompt_handler.ask_model(
                    sample["question"], supporting_facts, template
                )
                predictions[sample["id"]] = prediction
                correct_answers[sample["id"]] = sample['answer']

                sample_results.append(self.evaluator.sample_result(
                    sample, supporting_facts, prediction, model_response
                ))

                print(
                    f"[{i+1}/{sample_size}] "
                    f"{sample['answer']} | "
                    f"{prediction}"
                )

            score = 0
            for id in predictions:
                score += self.evaluator.score(predictions[id], correct_answers[id])
            average_f1 = score / sample_size if sample_size else 0
            print(f'{prompt_name} average F1: {average_f1}')

            output_path = self.evaluator.output_path(
                dataset_split, limit, prompt_name, self.client.model
            )
            self.evaluator.save_results(
                output_path, prompt_name, self.client.model, dataset_split,
                limit, average_f1, sample_results
            )
            print(f'Saved {len(sample_results)} samples to {output_path}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', '-m', default='groq', required=False,
                        help='choose the model to generate the answer')
    parser.add_argument('--dataset', '-d', default='validation', choices=['train','validation'], required=False,
                        help='choose the dataset (either train or validation)')  
    parser.add_argument('--limit', '-l', default=10, required=False, type=int,
                        help='number of samples to run')  
    args = parser.parse_args()
    llm = LLMClient(**MODELS[args.model])
    p = PromptPipeline(llm_client=llm)
    p.run(args.dataset, args.limit)
