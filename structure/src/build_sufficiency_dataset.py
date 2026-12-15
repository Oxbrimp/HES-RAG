"""Turn each HotPotQA question into up to 3 examples: all, some, or none of the gold evidence."""

import random
from pathlib import Path

from datasets import Dataset, load_dataset

SEED = 42
N_FACTS = 5  # every example shows exactly 5 (title, sentence_id) pairs


def fill_to_five(rng, pairs, pool):
    """Pad `pairs` up to 5 using random items from `pool` (repeating only if the pool is too small),
    then shuffle so position doesn't reveal which facts are gold."""
    pool = pool or pairs
    need = N_FACTS - len(pairs)
    extra = rng.sample(pool, min(need, len(pool)))
    extra += rng.choices(pool, k=need - len(extra))
    result = pairs + extra
    rng.shuffle(result)
    return result


def make_variants(sample, split):
    gold = list(zip(sample["supporting_facts"]["title"], sample["supporting_facts"]["sent_id"]))
    if len(gold) > N_FACTS:  # can't fit all gold into 5 slots
        return []

    # Every sentence in the context that is NOT gold = distractors
    gold_set = set(gold)
    distractors = [
        (title, i)
        for title, sentences in zip(sample["context"]["title"], sample["context"]["sentences"])
        for i in range(len(sentences))
        if (title, i) not in gold_set
    ]

    rng = random.Random(f"{SEED}:{split}:{sample['id']}")
    variants = [("all_gold", fill_to_five(rng, gold, distractors), "sufficient")]

    if len(gold) > 1:  # a strict subset only makes sense with 2+ gold facts
        some = rng.sample(gold, rng.randint(1, len(gold) - 1))
        variants.append(("some_gold", fill_to_five(rng, some, distractors), "insufficient"))

    if distractors:
        variants.append(("no_gold", fill_to_five(rng, [], distractors), "insufficient"))

    return [
        {
            "id": f"{sample['id']}__{category}",
            "source_id": sample["id"],
            "question": sample["question"],
            "context": sample["context"],
            "supporting_facts": {
                "title": [t for t, _ in pairs],
                "sent_id": [i for _, i in pairs],
            },
            "gold_supporting_facts": sample["supporting_facts"],
            "answer": answer,  # "sufficient" / "insufficient"
            "context_category": category,
            "original_answer": sample["answer"],
        }
        for category, pairs, answer in variants
    ]


def main():
    output=Path(__file__).resolve().parent.parent / "data" / "hotpotqa_sufficiency"
    source = load_dataset("hotpotqa/hotpot_qa", "distractor")
    (output / "data").mkdir(parents=True, exist_ok=True)

    for split in ("train", "validation"):
        def rows(split=split):
            for sample in source[split]:
                yield from make_variants(sample, split)

        path = output / "data" / f"{split}-00000-of-00001.parquet"
        Dataset.from_generator(rows).to_parquet(str(path))
        print(f"{split}: saved to {path}")


if __name__ == "__main__":
    main()