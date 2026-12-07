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

    def create_prompt(self, question, documents=None, template=None):

        context = ""
        if documents:
            # ( query & passage ) 
            context = "\n".join([f"{title} : {documents[title]}" for title in documents])

        if template is None:
            raise ValueError("A prompt template must be supplied")
        return template.replace("{context}", context).replace("{question}", question)

    def ask_model(self, question, supporting_facts, template):

        response = self.client.generate(
            self.create_prompt(question, supporting_facts, template)
        )

        return response

    def run(self, dataset_split: Literal['train', 'validation'], limit=10):

        validation_size = len(
            self.data_loader.validation_data
        )
        sample_size = min(validation_size, limit)

        for prompt_name, template in self.load_prompts().items():
            print(f'Running prompt template: {prompt_name}')
            predictions = {}
            correct_answers = {}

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
                    sample["question"], supporting_facts, template
                )
                predictions[sample["id"]] = prediction
                correct_answers[sample["id"]] = sample['answer']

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
            print(f'{prompt_name} average F1: {score/sample_size}')

        # with open(OUTPUT_FOLDER / f'prompting_{dataset_split}_set.txt', 'w') as f:
        #     json.dump(predictions, f, indent=2)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', '-m', default='groq', required=False,
                        help='choose the model to generate the answer')    
    args = parser.parse_args()
    llm = LLMClient(**MODELS[args.model])
    p = PromptPipeline(llm_client=llm)
    p.run('validation', 10)