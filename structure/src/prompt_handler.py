import random
from pathlib import Path

from .utils import get_supporting_facts

file_dir = Path(__file__).resolve().parent
PROMPTS_DIR = file_dir.parent / "prompts"
SEED = 42


class PromptHandler:
    def __init__(self, llm_client, data_loader, examples=3):
        random.seed(SEED)
        self.client = llm_client
        self.data_loader = data_loader

        train_set_length = len(self.data_loader.train_data)

        # indicies of the examples to use for few-shot (from training set)
        self.example_indicies = random.sample(range(0, train_set_length - 1), examples)

    @staticmethod
    def load_prompts(directory=PROMPTS_DIR):
        return {
            path.stem: path.read_text(encoding="utf-8-sig").strip()
            for path in sorted(directory.glob("*.txt"))
        }

    def create_prompt(self, question, documents=None, template: str = None):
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
