import json
import os
import re
import pandas as pd
from . import config
from .data import load_jsonl
from .hotpot_eval import get_em_score, get_f1_score, get_sp_scores
from .model import answer, load_reader


# parsing and scoring one reply ----------------

# first {...} block in the reply as a dict, None if there is none or it is not valid JSON
def parse_reply(reply):
    match = re.search(r"\{.*\}", reply, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


# converts predicted facts 
#   from [[paragraph number, sentence],] to [[title, sentence],]
#   drops invalid pairs (not numbers, or pointing outside paragraphs)
def to_titles(pairs, paragraphs):
    facts = []
    for pair in pairs if isinstance(pairs, list) else []:
        try:
            paragraph_number, sentence_number = int(pair[0]), int(pair[1])
        except (TypeError, ValueError, IndexError):
            continue

        paragraph_bounds_ok = paragraph_number >= 1 and paragraph_number <= len(paragraphs)
        sentence_bounds_ok = sentence_number >= 0 and sentence_number < len(paragraphs[paragraph_number - 1]["sentences"])
        if paragraph_bounds_ok and sentence_bounds_ok:
            facts.append([paragraphs[paragraph_number - 1]["title"], sentence_number])
    return facts


# one result line: parsed answer, supporting facts and scores
def score_row(row, reply, n_tokens=None):
    parsed = parse_reply(reply)
    pred_answer = str(parsed.get("answer", "")) if parsed else ""
    facts = to_titles(parsed.get("supporting_facts", []), row["paragraphs"]) if parsed else []

    result = {"id": row["id"], "type": row.get("type", ""), "case": row.get("case", ""),
              "prompt_tokens": n_tokens, "valid_json": parsed is not None, "pred_answer": pred_answer,
              "pred_sp": json.dumps(facts, ensure_ascii=False), "reply": reply}
    if "answer" in row:
        result["gold_answer"] = row["answer"]
        result["em"] = get_em_score(pred_answer, row["answer"])
        result["f1"] = get_f1_score(pred_answer, row["answer"])[0]
    if "gold_sp" in row:
        result["sp_em"], result["sp_f1"] = get_sp_scores(facts, row["gold_sp"])
    return result


# full run results ----------------

# mean scores of one evaluation run (overall and by question type)
def summarise(results, **labels):
    summary = dict(labels)
    summary["n"] = len(results)
    summary["valid_json"] = results["valid_json"].astype(bool).mean()
    summary["too_long"] = int((results["reply"] == "PROMPT_TOO_LONG").sum())

    for metric in ["em", "f1", "sp_em", "sp_f1"]:
        if metric in results:
            summary[metric] = results[metric].mean()

    if "em" in results:
        for question_type, group in results.groupby("type"):
            if question_type:
                summary[f"em_{question_type}"] = group["em"].mean()
                summary[f"f1_{question_type}"] = group["f1"].mean()
    return summary


def write_predictions(results, path):
    predictions = {"answer": dict(zip(results["id"], results["pred_answer"].astype(str))),
                   "sp": {q_id: json.loads(facts) for q_id, facts in zip(results["id"], results["pred_sp"])}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False)


def read_results(path):
    text_columns = {c: str for c in ["id", "type", "case", "pred_answer", "gold_answer", "pred_sp", "reply"]}
    return pd.read_csv(path, dtype=text_columns, keep_default_na=False)


# running the reader ----------------

# runs the reader on one file of reader rows, returns the per-question results
#   writes in out_dir:
#       eval_<tag>_<file>.csv - line per question (reply, answer, scores)
#       pred_<tag>_<file>.json - predictions
#       summary.csv - one line added per file
#   skips questions already present in csv
def evaluate_file(model, tokenizer, path, out_dir, tag, limit=None):
    file_name = os.path.splitext(os.path.basename(path))[0]
    csv_path = f"{out_dir}/eval_{tag}_{file_name}.csv"
    rows = load_jsonl(path)[:limit]

    results = read_results(csv_path).to_dict("records") if os.path.exists(csv_path) else []
    done_ids = {result["id"] for result in results}
    todo_rows = [row for row in rows if row["id"] not in done_ids]
    print(f"{file_name}: {len(rows)} questions, {len(done_ids)} already done", flush=True)

    for row, output in zip(todo_rows, answer(model, tokenizer, todo_rows)):
        results.append(score_row(row, output["reply"], output["prompt_tokens"]))
        if len(results) % 50 == 0:   # save progress every 50 questions
            pd.DataFrame(results).to_csv(csv_path, index=False)
            print(f"  {len(results)}/{len(rows)}", flush=True)

    results = pd.DataFrame(results)
    results.to_csv(csv_path, index=False)
    write_predictions(results, f"{out_dir}/pred_{tag}_{file_name}.json")

    summary = summarise(results, tag=tag, data=file_name)
    summary_path = f"{out_dir}/summary.csv"
    pd.DataFrame([summary]).to_csv(summary_path, mode="a", index=False, header=not os.path.exists(summary_path))
    print(summary, flush=True)
    return results


# loads the reader and evaluates it on each data file
#   adapter_path: adapter folder or Hugging Face repo id, None for the untrained base model (zero-shot)
#   tag: run name used in the output files, e.g. "zeroshot"
#   limit: only the first N questions of each file
def evaluate(adapter_path, tag, out_dir, data_paths, limit=None):
    os.makedirs(out_dir, exist_ok=True)
    model, tokenizer = load_reader(adapter_path)
    print("model:", adapter_path or config.BASE_MODEL, "| device:", model.device, flush=True)
    for path in data_paths:
        evaluate_file(model, tokenizer, path, out_dir, tag, limit)
