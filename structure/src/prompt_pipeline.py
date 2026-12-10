import argparse
from typing import Literal
import os, json
from pathlib import Path
import random

from .hotpot_loader import HotPotDataLoader
from .llm_client import LLMClient, MODELS
from .utils import f1_score, get_supporting_facts

file_dir = Path(__file__).resolve().parent
OUTPUT_FOLDER = file_dir.parent / "outputs"
PROMPTS_DIR = file_dir.parent / "prompts"
LOW_SCORE_THRESHOLD = 0.5
SEED = 42

class PromptPipeline:

    def __init__(self, llm_client: LLMClient, examples: int = 3):
        random.seed(SEED)

        self.data_loader = HotPotDataLoader()
        self.client: LLMClient = llm_client

        train_set_length = len(self.data_loader.train_data)

        # indicies of the examples to use for few-shot (from training set)
        self.example_indicies = random.sample(range(0, train_set_length - 1), examples)

    @staticmethod
    def load_prompts(directory=PROMPTS_DIR):
        return {
            path.stem: path.read_text(encoding="utf-8-sig").strip()
            for path in sorted(directory.glob("*.txt"))
        }

    def create_prompt(self, question, documents=None, template: str =None):

        context = ""
        if documents:
            # ( query & passage ) 
            context = f'{documents}'

        if template is None:
            raise ValueError("A prompt template must be supplied")

        if "{examples}" in template:

            examples = ''
            for ex_idx in self.example_indicies:
                sample = self.data_loader.get_sample(ex_idx, 'train')

                ex_context = get_supporting_facts(sample['supporting_facts'], sample['context'])
                ex_question = sample['question']
                ex_answer = sample['answer']

                examples += f"Context: {ex_context}\nQuestion: {ex_question}\nAnswer: {ex_answer}\n---\n"

            template = template.replace("{examples}", examples)
        
        return template.replace("{context}", context).replace("{question}", question)

    def ask_model(self, question, supporting_facts, template):

        response = self.client.generate(
            self.create_prompt(question, supporting_facts, template)
        )

        model_response = response

        # special answer indicator for cot prompts
        final_answer_marker = "Final answer:"
        if final_answer_marker in response:
            response = response.rsplit(final_answer_marker, 1)[-1]

        return response.strip(), model_response

    def run(self, dataset_split: Literal['train', 'validation'], limit=10):

        split_data = {
            'train': self.data_loader.train_data,
            'validation': self.data_loader.validation_data,
        }[dataset_split]
        sample_size = min(len(split_data), limit)

        for prompt_name, template in self.load_prompts().items():
            print(f'Running prompt template: {prompt_name}')
            predictions = {}
            correct_answers = {}
            sample_results = []

            for i in range(sample_size):
                sample = self.data_loader.get_sample(
                    i,
                    split=dataset_split
                )

                supporting_facts = get_supporting_facts(sample['supporting_facts'], sample['context'])
                
                prediction, model_response = self.ask_model(
                    sample["question"], supporting_facts, template
                )
                predictions[sample["id"]] = prediction
                correct_answers[sample["id"]] = sample['answer']

                sample_f1 = f1_score(prediction, sample['answer'])[0]
                sample_results.append({
                    "id": sample["id"],
                    "context": dict(supporting_facts),
                    "question": sample["question"],
                    "actual_answer": sample["answer"],
                    "predicted_answer": prediction,
                    "model_response": model_response,
                    "f1_score": sample_f1,
                    "below_f1_threshold": sample_f1 < LOW_SCORE_THRESHOLD,
                })

                print(
                    f"[{i+1}/{sample_size}] "
                    f"{sample['answer']} | "
                    f"{prediction}"
                )

            score = 0
            for id in predictions:
                score += f1_score(
                    predictions[id], correct_answers[id]
                )[0]
            average_f1 = score / sample_size if sample_size else 0
            print(f'{prompt_name} average F1: {average_f1}')

            results_folder = OUTPUT_FOLDER / "prompt_results"
            results_folder.mkdir(parents=True, exist_ok=True)
            model_slug = self.client.model.replace("/", "_").replace(":", "_")
            output_path = results_folder / (
                f"{dataset_split}_{limit}_{prompt_name}_{model_slug}.json"
            )
            with output_path.open("w", encoding="utf-8") as output_file:
                json.dump({
                    "prompt": prompt_name,
                    "model": self.client.model,
                    "dataset_split": dataset_split,
                    "limit": limit,
                    "f1_threshold": LOW_SCORE_THRESHOLD,
                    "average_f1": average_f1,
                    "sample_count": len(sample_results),
                    "samples": sample_results,
                }, output_file, indent=2, ensure_ascii=False)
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