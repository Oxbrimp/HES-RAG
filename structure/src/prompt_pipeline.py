import argparse
from typing import Literal
import os, json
from pathlib import Path
from collections import defaultdict
from .hotpot_loader import HotPotDataLoader
from .llm_client import LLMClient, MODELS
from .utils import f1_score

file_dir = Path(__file__).resolve().parent
OUTPUT_FOLDER = file_dir.parent / "outputs"
PROMPTS_DIR = file_dir.parent / "prompts"
LOW_SCORE_THRESHOLD = 0.5

class PromptPipeline:

    def __init__(self, llm_client: LLMClient):
        self.data_loader = HotPotDataLoader()
        self.client: LLMClient = llm_client

    @staticmethod
    def load_prompts(directory=PROMPTS_DIR):
        return {
            path.stem: path.read_text(encoding="utf-8-sig").strip()
            for path in sorted(directory.glob("*.txt"))
        }

    def create_prompt(
        self, question, documents=None, template=None, example_exclude_id=None
    ):

        context = ""
        if documents:
            # ( query & passage ) 
            context = "\n".join([f"{title} : {documents[title]}" for title in documents])

        if template is None:
            raise ValueError("A prompt template must be supplied")
        examples = (
            self.format_training_examples(exclude_id=example_exclude_id)
            if "{examples}" in template else ""
        )
        return (
            template.replace("{examples}", examples)
            .replace("{context}", context)
            .replace("{question}", question)
        )

    def format_training_examples(self, count=2, exclude_id=None):
        examples = []
        for sample in self.data_loader.train_data:
            if sample["id"] == exclude_id:
                continue

            context_by_title = dict(zip(
                sample["context"]["title"],
                sample["context"]["sentences"],
            ))
            supporting_context = defaultdict(list)
            for title, sentence_id in zip(
                sample["supporting_facts"]["title"],
                sample["supporting_facts"]["sent_id"],
            ):
                supporting_context[title].append(
                    context_by_title[title][sentence_id]
                )

            context = "\n".join(
                f"{title} : {' '.join(sentences)}"
                for title, sentences in supporting_context.items()
            )
            examples.append(
                f"Context:\n{context}\n"
                f"Question: {sample['question']}\n"
                f"Answer: {sample['answer']}"
            )
            if len(examples) == count:
                break

        return "\n\n".join(examples)

    def ask_model(self, question, supporting_facts, template, example_exclude_id=None):

        response = self.client.generate(
            self.create_prompt(
                question,
                supporting_facts,
                template,
                example_exclude_id,
            )
        )

        return response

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
            low_score_samples = []

            for i in range(sample_size):
                sample = self.data_loader.get_sample(
                    i,
                    split=dataset_split
                )

                processed_context = dict(zip(
                    sample['context']['title'],
                    sample['context']['sentences']
                ))

                support = sample['supporting_facts']

                supporting_facts = defaultdict(str)
                for title, sent_id in zip(support['title'], support['sent_id']):
                    supporting_facts[title] += processed_context[title][sent_id]
                
                prediction = self.ask_model(
                    sample["question"],
                    supporting_facts,
                    template,
                    example_exclude_id=sample["id"],
                )
                predictions[sample["id"]] = prediction
                correct_answers[sample["id"]] = sample['answer']

                sample_f1 = f1_score(prediction, sample['answer'])[0]
                if sample_f1 < LOW_SCORE_THRESHOLD:
                    low_score_samples.append({
                        "id": sample["id"],
                        "context": dict(supporting_facts),
                        "question": sample["question"],
                        "actual_answer": sample["answer"],
                        "predicted_answer": prediction,
                        "f1_score": sample_f1,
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

            low_score_folder = OUTPUT_FOLDER / "low_score_samples"
            low_score_folder.mkdir(parents=True, exist_ok=True)
            model_slug = self.client.model.replace("/", "_").replace(":", "_")
            output_path = low_score_folder / (
                f"{dataset_split}_{prompt_name}_{model_slug}.json"
            )
            with output_path.open("w", encoding="utf-8") as output_file:
                json.dump({
                    "prompt": prompt_name,
                    "model": self.client.model,
                    "dataset_split": dataset_split,
                    "f1_threshold": LOW_SCORE_THRESHOLD,
                    "samples": low_score_samples,
                }, output_file, indent=2, ensure_ascii=False)
            print(
                f'Saved {len(low_score_samples)} samples below F1 '
                f'{LOW_SCORE_THRESHOLD} to {output_path}'
            )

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