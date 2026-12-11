from .hotpot_loader import HotPotDataLoader
from .utils import get_supporting_facts
from itertools import islice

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
