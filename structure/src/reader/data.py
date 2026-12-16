# data prep for the llm reader fine-tuning
#   question filter
#   train / held-out split 
#   paragraph choice

# a row is one question:
#   {"id", "question", "paragraphs": [{"title", "sentences": [...]}, ...],
#   (optional for scoring): "answer", "gold_sp": [[title, sent_id], ...], "type", "case"}
import os
import json
import random
from collections import Counter

from . import config
from .hotpot_eval import get_norm_answer
from .prompts import render_prompt, render_train


def load_hotpot():
    from datasets import load_dataset
    dataset = load_dataset("hotpotqa/hotpot_qa", "distractor")
    return dataset["train"], dataset["validation"]


# question filter and split ----------------------------------------------------------------

# returns reason for question rejection (from training), None if kept
def question_rejection(record, n_paragraphs=config.N_PARAGRAPHS, max_answer_words=config.MAX_ANSWER_WORDS):
    titles = record["context"]["title"]
    sentences = record["context"]["sentences"]

    if len(titles) < n_paragraphs:
        return "fewer than 5 paragraphs"
    if len(record["answer"].split()) > max_answer_words:
        return "long answer"

    # reject if supporting facts don't point to real title/sentence inside paragraph
    for title, sentence_id in zip(record["supporting_facts"]["title"], record["supporting_facts"]["sent_id"]):
        if title not in titles or sentence_id >= len(sentences[titles.index(title)]):
            return "bad supporting fact"

    # reject if answer doesn't appear in gold paragraphs (yes/no answers skipped)
    answer = get_norm_answer(record["answer"])
    if answer not in ("yes", "no"):
        gold_titles = set(record["supporting_facts"]["title"])
        gold_text = get_norm_answer(" ".join(
            " ".join(sentences[i]) for i, title in enumerate(titles) if title in gold_titles))
        if answer not in gold_text:
            return "answer not in gold text"
    return None


# creates a split of training and held-out questions 
#   returns (train_idx, heldout_idx, rejection counts)
#       held-out: hard questions only
#       training: eligible questions whose text is not in the held-out set
def make_split(train, seed=config.SEED, n_train=config.N_TRAIN, n_heldout=config.N_HELDOUT):
    rejections = [question_rejection(record) for record in train]
    eligible = [i for i, reason in enumerate(rejections) if reason is None]
    levels = train["level"]
    question_texts = [text.strip().lower() for text in train["question"]]

    rand = random.Random(seed)

    # the long-answer and answer-in-text filters are not applied to held-out questions
    heldout_pool = [i for i in range(len(train))
                    if levels[i] == "hard" and rejections[i] not in ("fewer than 5 paragraphs", "bad supporting fact")]
    heldout_idx = sorted(rand.sample(heldout_pool, n_heldout))
    heldout_texts = {question_texts[i] for i in heldout_idx}

    train_pool = [i for i in eligible if question_texts[i] not in heldout_texts]
    train_idx = sorted(rand.sample(train_pool, n_train))
    return train_idx, heldout_idx, Counter(rejections)


# paragraphs for one question ----------------------------------------------------------------

# builds reader input for one question, 
#   i - index in train split
#   keeps both/one/no gold paragraphs (shares in config)
#   fills up with distractors to n_paragraphs, then shuffles
def choose_paragraphs(record, i, shares=config.SHARES, seed=config.SEED, n_paragraphs=config.N_PARAGRAPHS):
    rand = random.Random(f"{seed}-{i}")

    paragraphs = list(zip(record["context"]["title"], record["context"]["sentences"]))
    gold_titles = list(dict.fromkeys(record["supporting_facts"]["title"]))
    gold = [p for p in paragraphs if p[0] in gold_titles]
    distractors = [p for p in paragraphs if p[0] not in gold_titles]

    n_gold_kept = rand.choices([len(gold), 1, 0], weights=shares)[0]
    if n_paragraphs - n_gold_kept > len(distractors):   # not enough distractors: keep all gold
        n_gold_kept = len(gold)

    chosen = rand.sample(gold, n_gold_kept) + rand.sample(distractors, n_paragraphs - n_gold_kept)
    rand.shuffle(chosen)

    kept_titles = {title for title, _ in chosen}
    supporting_facts = zip(record["supporting_facts"]["title"], record["supporting_facts"]["sent_id"])
    return {
        "idx": i,
        "id": record["id"],
        "question": record["question"],
        "answer": record["answer"],
        "type": record["type"],
        "level": record["level"],
        "case": {len(gold): "both", 1: "one", 0: "none"}[n_gold_kept],
        "paragraphs": [{"title": title, "sentences": sentences} for title, sentences in chosen],
        "supporting_facts": [(title, sent_id) for title, sent_id in supporting_facts if title in kept_titles],
    }


# all gold supporting facts of a question
#   [[title, sent_id], ...]
def gold_sp(record):
    facts = record["supporting_facts"]
    return [[title, sent_id] for title, sent_id in zip(facts["title"], facts["sent_id"])]


# row from retrieved documents (best first)
#   docs = [{"title", "sentences": [...]}, ...]
#   document with only "text" becomes one sentence
#       supporting facts are not scored by sentence
def from_retrieved(q_id, question, docs, k=config.N_PARAGRAPHS, answer=None, gold=None, q_type=None):
    paragraphs = []
    for doc in docs[:k]:
        sentences = doc.get("sentences") or [doc["text"]]
        paragraphs.append({"title": doc["title"], "sentences": list(sentences)})

    row = {"id": q_id, "question": question, "paragraphs": paragraphs, "case": "retrieved", "type": q_type or ""}
    if answer is not None:
        row["answer"] = answer
    if gold is not None:
        row["gold_sp"] = gold
    return row


# files ----------------------------------------------------------------

def save_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# writes train.jsonl, heldout_both.jsonl, heldout_one.jsonl and data_summary.json
#   returns data_summary
#   train: prompt + reply rendered with the chat template, rows over the token limit are dropped
#   held-out: two conditions, "both" (both gold paragraphs) and "one" (one gold paragraph removed)
def prepare(train, tokenizer, out_dir, n_train=config.N_TRAIN, shares=config.SHARES):
    seed = config.SEED
    train_idx, heldout_idx, rejections = make_split(train, seed, n_train)

    train_rows = [choose_paragraphs(train[i], i, shares, seed) for i in train_idx]
    for row in train_rows:
        row["prompt"] = render_prompt(row, tokenizer)
        row["text"] = render_train(row, tokenizer)
        row["n_tokens"] = len(tokenizer(row["text"], add_special_tokens=False)["input_ids"])
    kept_rows = [row for row in train_rows if row["n_tokens"] <= config.MAX_SEQ_LEN]

    eval_order = random.Random(seed).sample(heldout_idx, len(heldout_idx))# fixed random order
    heldout = {}
    for condition, condition_shares in [("both", (1, 0, 0)), ("one", (0, 1, 0))]:
        rows = [choose_paragraphs(train[i], i, condition_shares, seed) for i in eval_order]
        for row in rows:
            row["prompt"] = render_prompt(row, tokenizer)
            row["gold_sp"] = gold_sp(train[row["idx"]]) # all gold, also when one paragraph is removed
        heldout[condition] = rows

    os.makedirs(out_dir, exist_ok=True)
    save_jsonl(kept_rows, f"{out_dir}/train.jsonl")
    save_jsonl(heldout["both"], f"{out_dir}/heldout_both.jsonl")
    save_jsonl(heldout["one"], f"{out_dir}/heldout_one.jsonl")

    data_summary = {
        "model": config.BASE_MODEL, "seed": seed, "max_seq_len": config.MAX_SEQ_LEN,
        "n_paragraphs": config.N_PARAGRAPHS, "max_answer_words": config.MAX_ANSWER_WORDS,
        "shares": dict(zip(["both", "one", "none"], shares)),
        "rejected": {str(reason): count for reason, count in rejections.items()},
        "train_idx": train_idx, "heldout_idx": eval_order,
        "n_train_kept": len(kept_rows), "n_dropped_too_long": len(train_rows) - len(kept_rows),
        "train_cases": dict(Counter(row["case"] for row in kept_rows)),
        "heldout_one_cases": dict(Counter(row["case"] for row in heldout["one"])),
    }
    with open(f"{out_dir}/data_summary.json", "w") as f:
        json.dump(data_summary, f)
    return data_summary
