import random
import re
import time
from pathlib import Path

from ..utils import get_supporting_facts

file_dir = Path(__file__).resolve().parent
TEMPLATES_DIR = file_dir / "templates"
PROMPTS_DIR = TEMPLATES_DIR / "normal"
SEED = 42


class PromptHandler:
    def __init__(self, llm_client, data_loader, examples=3, exclude_ids=None):
        self.client = llm_client
        self.data_loader = data_loader
        excluded = {str(qid) for qid in (exclude_ids or set())}
        eligible = [
            index for index, qid in enumerate(self.data_loader.train_data["id"])
            if str(qid) not in excluded
        ]
        if examples > len(eligible):
            raise ValueError("Not enough non-evaluation training examples for few-shot prompts")
        self.example_indicies = random.Random(SEED).sample(eligible, examples)

    @staticmethod
    def load_prompts(directory=PROMPTS_DIR):
        return {
            path.stem: path.read_text(encoding="utf-8-sig").strip()
            for path in sorted(directory.glob("*.txt"))
        }

    def build_prompt_details(self, question, documents=None, template: str = None):
        context = ""
        if documents:
            if isinstance(documents, list):
                context = "\n".join(
                    f"{document['title']}: {document['text']}"
                    for document in documents
                )
            elif isinstance(documents, dict):
                context = "\n".join(
                    f"{title}: {text}" for title, text in documents.items()
                )
            else:
                context = str(documents)

        if template is None:
            raise ValueError("A prompt template must be supplied")

        few_shot_examples = []
        if "{examples}" in template:
            examples = ''
            for ex_idx in self.example_indicies:
                sample = self.data_loader.get_sample(ex_idx, 'train')

                ex_context = get_supporting_facts(sample['supporting_facts'], sample['context'])
                ex_question = sample['question']
                ex_answer = sample['answer']
                few_shot_examples.append({
                    "id": str(sample["id"]),
                    "context": ex_context,
                    "question": ex_question,
                    "answer": ex_answer,
                })
                examples += f"Context: {ex_context}\nQuestion: {ex_question}\nAnswer: {ex_answer}\n---\n"

            template = template.replace("{examples}", examples)

        prompt = template.replace("{context}", context).replace("{question}", question)
        return prompt, few_shot_examples

    def create_prompt(self, question, documents=None, template: str = None):
        prompt, _ = self.build_prompt_details(question, documents, template)
        return prompt

    def ask_model(self, question, supporting_facts, template):
        prompt, few_shot_examples = self.build_prompt_details(
            question, supporting_facts, template
        )
        start = time.perf_counter()
        if hasattr(self.client, "generate_with_metadata"):
            response, api_metadata = self.client.generate_with_metadata(prompt)
        else:
            response = self.client.generate(prompt)
            api_metadata = {"metadata_available": False}
        api_metadata["latency_seconds"] = round(time.perf_counter() - start, 6)

        model_response = response

        # special answer indicator for cot prompts
        final_answer_marker = "Final answer:"
        if final_answer_marker in response:
            response = response.rsplit(final_answer_marker, 1)[-1]

        return {
            "prediction": response.strip(),
            "model_response": model_response,
            "prompt_text": prompt,
            "few_shot_examples": few_shot_examples,
            "api_metadata": api_metadata,
        }


class SufficiencyPromptHandler:
    """Builds a sufficiency prompt and parses its decision and retrieval query."""

    def __init__(self, llm_client, template_path=None, examples=None):
        self.client = llm_client
        self.template_path = template_path or (
            TEMPLATES_DIR / "sufficiency" / "few-shot.txt"
        )
        self.examples = examples or []

    def create_prompt(self, question, documents):
        template = self.template_path.read_text(encoding="utf-8-sig").strip()
        examples = "\n---\n".join(
            self.format_example(sample, evidence)
            for sample, evidence in self.examples
        )
        return (
            template.replace("{examples}", examples)
            .replace("{context}", str(documents))
            .replace("{question}", question)
        )

    @staticmethod
    def format_example(sample, evidence):
        decision = sample["answer"]
        query = (
            f"Search for evidence that answers: {sample['question']}"
            if decision == "insufficient"
            else ""
        )
        return (
            f"Question: {sample['question']}\n"
            f"Evidence:\n{evidence}\n"
            f"Decision: {decision}\n"
            f"Query: {query}"
        )

    @staticmethod
    def parse_response(response):
        decision_match = re.search(
            r"(?im)^\s*Decision\s*:\s*(sufficient|insufficient)\s*$",
            response,
        )
        query_match = re.search(r"(?im)^\s*Query\s*:\s*(.*)$", response)
        if decision_match is None:
            raise ValueError("Response did not contain a valid Decision line")

        decision = decision_match.group(1).lower()
        query = query_match.group(1).strip() if query_match else ""
        if decision == "insufficient" and not query:
            raise ValueError("An insufficient decision must include a retrieval query")
        return decision, query

    def ask_model(self, question, documents):
        model_response = self.client.generate(self.create_prompt(question, documents))
        decision, query = self.parse_response(model_response)
        return decision, query, model_response
