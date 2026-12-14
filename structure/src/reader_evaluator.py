
import argparse
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

DEFAULT_ADAPTER = "e-p-i-t-o-m-e/reader-5k-mix80-s55"


def parse_reply(reply, titles):
    """Raw JSON reply -> (answer, supporting facts as [title, sentence_id], parsed_ok).
    Paragraph numbers in the reply start at 1 and refer to the order of `titles`."""
    try:
        obj = json.loads(reply)
        answer = str(obj.get("answer", "")).strip()
    except Exception:
        return "", [], False
    sp = []
    for item in obj.get("supporting_facts", []) or []:
        try:
            p, s = int(item[0]), int(item[1])
        except Exception:
            continue
        if 1 <= p <= len(titles):
            sp.append([titles[p - 1], s])
    return answer, sp, True


def load_questions(ids):
    """id -> question text, looked up in HotpotQA train, then validation."""
    from datasets import load_dataset
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor")
    found = {}
    for split in ("train", "validation"):
        col = ds[split]["id"]
        pos = {qid: i for i, qid in enumerate(col)}
        for qid in ids:
            if qid in pos and qid not in found:
                found[qid] = ds[split][pos[qid]]["question"]
    missing = [q for q in ids if q not in found]
    if missing:
        raise SystemExit(f"{len(missing)} ids not found in HotpotQA (first: {missing[:3]})")
    return found


def build_rows(retrieved, questions, documents, k):
    rows = []

    for qid, doc_ids in retrieved.items():
        top = doc_ids[:k]
        rows.append({"id": qid, "question": questions[qid],
                     "paragraphs": [{"title": documents[i]["title"], "sentences": documents[i]["sentences"]}
                                    for i in top]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieved", default="results/retrieved_hybrid.json", help="{question id: [doc ids]} from evaluation_baselines.py")
    ap.add_argument("--documents", default=os.path.join(HERE, "..", "data", "documents.pkl"))
    ap.add_argument("--k", type=int, default=5, help="paragraphs per question (the adapter was trained with 5)")
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER, help="HF id or local folder; 'none' = untrained base model")
    ap.add_argument("--name", default="qwen_ft")
    ap.add_argument("--out", default="results_reader")


    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (timing test)")
    ap.add_argument("--exclude-ids", default=None, help="JSON list of ids the adapter was TRAINED on: skipped")
    ap.add_argument("--check", action="store_true", help="build and print the first evidence block, then exit (no model)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if not args.check:
        import unsloth                               
        from unsloth import FastLanguageModel

    from reader import config, prompts               

    retrieved = json.load(open(args.retrieved))
    if args.exclude_ids:
        drop = {str(i) for i in json.load(open(args.exclude_ids))}
        before = len(retrieved)
        retrieved = {q: d for q, d in retrieved.items() if q not in drop}
        print(f"Excluded {before - len(retrieved)} questions the adapter was trained on; {len(retrieved)} remain")
    if args.limit:
        retrieved = dict(list(retrieved.items())[:args.limit])

    documents = pickle.load(open(args.documents, "rb"))
    print("Documents loaded:", len(documents))
    if "sentences" not in documents[0]:
        raise SystemExit("documents.pkl has no 'sentences' field. Add  \"sentences\": sent_list  to CorpusBuilder.build, "
                         "delete documents.pkl and rebuild it (embeddings and indexes stay valid).")

    questions = load_questions(list(retrieved))
    rows = build_rows(retrieved, questions, documents, args.k)

    if args.check:
        r = rows[0]
        print("\nQUESTION:", r["question"], "\n")
        print(prompts.write_evidence(r["paragraphs"]))
        print(f"\n{len(rows)} reader rows ready. If the evidence above looks right, run without --check.")
        return

    adapter = None if args.adapter.lower() == "none" else args.adapter
    max_seq = getattr(config, "MAX_SEQ_LEN", 2048)
    max_new = getattr(config, "MAX_NEW_TOKENS", 128)
    print("Loading", adapter or config.BASE_MODEL)
    model, tokenizer = FastLanguageModel.from_pretrained(model_name=adapter or config.BASE_MODEL,
                                                         max_seq_length=max_seq, load_in_4bit=True)
    FastLanguageModel.for_inference(model)

    import torch
    raw_path = f"{args.out}/{args.name}_raw.jsonl"
    done = {}
    if os.path.exists(raw_path):                     # resume after a crash
        for line in open(raw_path, encoding="utf-8"):
            r = json.loads(line)
            done[r["id"]] = r
        print(f"Resuming: {len(done)} questions already done")

    t0, n_new = time.time(), 0
    with open(raw_path, "a", encoding="utf-8") as raw:
        for row in rows:
            if row["id"] in done:
                continue
            prompt = prompts.render_prompt(row, tokenizer)
            n_prompt = len(tokenizer(text=prompt, add_special_tokens=False)["input_ids"])
            if n_prompt > max_seq:
                reply = "PROMPT_TOO_LONG"
            else:
                inputs = tokenizer(text=prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
                with torch.no_grad():
                    out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
                reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            rec = {"id": row["id"], "prompt_tokens": n_prompt, "reply": reply,
                   "titles": [p["title"] for p in row["paragraphs"]]}
            raw.write(json.dumps(rec, ensure_ascii=False) + "\n"); raw.flush()
            done[row["id"]] = rec
            n_new += 1
            if n_new % 25 == 0:
                rate = (time.time() - t0) / n_new
                print(f"{len(done)}/{len(rows)} done | {rate:.1f}s/question | ETA {(len(rows) - len(done)) * rate / 60:.0f} min")

    answers, sps, too_long, bad_json = {}, {}, 0, 0
    for qid in retrieved:
        rec = done[qid]
        if rec["reply"] == "PROMPT_TOO_LONG":
            too_long += 1
        ans, sp, ok = parse_reply(rec["reply"], rec["titles"])
        bad_json += int(not ok and rec["reply"] != "PROMPT_TOO_LONG")
        answers[qid], sps[qid] = ans, sp

    with open(f"{args.out}/{args.name}_predictions.json", "w", encoding="utf-8") as f:
        json.dump({"answer": answers, "sp": sps}, f, ensure_ascii=False)       # official HotpotQA prediction format
    stats = {"name": args.name, "adapter": adapter or "none (base model)", "base_model": config.BASE_MODEL,
             "k": args.k, "n": len(retrieved), "prompt_too_long": too_long, "unparseable_json": bad_json,
             "max_seq_len": max_seq, "seconds_this_run": round(time.time() - t0, 1)}
    json.dump(stats, open(f"{args.out}/{args.name}_stats.json", "w"), indent=2)
    print(stats)


if __name__ == "__main__":
    main()