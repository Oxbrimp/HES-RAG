from .hotpot_loader import HotPotDataLoader
from .utils import get_supporting_facts
from itertools import islice
import json
from pathlib import Path

from datasets import load_dataset


class HotPotSampleProvider:
    """Provides samples and supporting context from HotPotQA."""

    def __init__(self, data_loader=None):
        self.data_loader = data_loader or HotPotDataLoader()

    def get_samples(self, dataset_split, limit):
        split_data = {
            'train': self.data_loader.train_data,
            'validation': self.data_loader.validation_data,
        }[dataset_split]
        sample_size = min(len(split_data), limit)

        for i in range(sample_size):
            sample = self.data_loader.get_sample(i, split=dataset_split)
            yield sample, get_supporting_facts(
                sample['supporting_facts'], sample['context']
            )

    def get_sample_count(self, dataset_split, limit):
        split_data = {
            'train': self.data_loader.train_data,
            'validation': self.data_loader.validation_data,
        }[dataset_split]
        return min(len(split_data), limit)


class HFSufficiencySampleProvider:
    """Streams sufficiency examples from the public Hugging Face dataset."""

    def __init__(self, dataset_id="JAMM032/hotpotqa-sufficiency"):
        self.dataset_id = dataset_id

    def get_samples(self, dataset_split, limit):
        samples = load_dataset(
            self.dataset_id, split=dataset_split, streaming=True
        )
        for sample in islice(samples, limit):
            context = get_supporting_facts(
                sample['supporting_facts'], sample['context']
            )
            yield sample, context


class JsonlPromptSampleProvider:
    """Reads report holdout questions with precomputed retrieved paragraphs."""

    def __init__(self, input_file, context_key="hybrid_rrf", data_loader=None):
        self.input_file = Path(input_file)
        self.context_key = context_key
        self.samples = []
        self.few_shot_examples = []
        with self.input_file.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    sample = json.loads(line)
                    if not self.few_shot_examples and sample.get("few_shot_examples"):
                        self.few_shot_examples = sample["few_shot_examples"]
                    self.samples.append(sample)
        self.sample_ids = {str(sample["id"]) for sample in self.samples}

    def get_samples(self, dataset_split, limit):
        for record in self.samples[:limit]:
            sample = {
                "id": str(record["id"]),
                "question": record["question"],
                "answer": record["answer"],
                "supporting_facts": record.get("reference", {}).get(
                    "supporting_facts", {"title": [], "sent_id": []}
                ),
            }
            yield sample, record["retrieved_contexts"][self.context_key]

    def get_sample_count(self, dataset_split, limit):
        return min(len(self.samples), limit)


class JsonlSufficiencySampleProvider:
    """Reads locally generated sufficiency variants from JSONL."""

    def __init__(self, input_file):
        self.input_file = Path(input_file)
        self.dataset_id = self.input_file.name
        self.few_shot_examples = []
        with self.input_file.open(encoding="utf-8") as source:
            first_line = next((line for line in source if line.strip()), None)
        if first_line:
            raw_examples = json.loads(first_line).get("few_shot_examples", [])
            self.few_shot_examples = [
                (example["sample"], example["evidence"])
                for example in raw_examples
            ]

    def get_samples(self, dataset_split, limit):
        count = 0
        with self.input_file.open(encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                sample = json.loads(line)
                context = get_supporting_facts(
                    sample["supporting_facts"], sample["context"]
                )
                yield sample, context
                count += 1
                if count >= limit:
                    break
