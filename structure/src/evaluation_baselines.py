"""
evaluation_baselines.py : the ONE central place for evaluation metrics. Self-contained (no other project files needed
except your RAG script for retrieval mode).

MODE 1, retrieval evaluation (dense vs BM25 vs hybrid RRF): recall tables, figures, case studies.
    python evaluation_baselines.py --rag-module rag_pipeline --holdout 1000 --out results
    python evaluation_baselines.py --rag-module .\\structure\\src\\rag_pipeline.py --holdout 50 --out results_smoke
    python evaluation_baselines.py --data file --data-file my_questions.json --out results_custom
    python evaluation_baselines.py --data dev --confirm-final --out results_dev     # final frozen run only (logged)
    add --e2e 200 for end-to-end EM/F1 with the Mistral reader (API calls!)

MODE 2, answer scoring for ANY prediction files (Mistral, prompted/CoT, fine-tuned Qwen, HES variants):
    python evaluation_baselines.py --predictions preds_a.json preds_b.json --names mistral qwen --out results_answers
    (same --data heldout|dev|file options choose the gold questions; no RAG or API needed)
    Prediction files: {id: answer}, {"answer": {id: answer}, "sp": {...}}, {id: {"answer": ...}}, raw JSON replies, or JSONL.

Protocol: held-out = slice of TRAIN (seed 142). Gold titles are used only to MEASURE recall / label analysis groups,
never for retrieval. Dev needs --confirm-final and every use is logged to DEV_USAGE_LOG.txt.
"""
import argparse
import importlib
import json
import os
import re
import string
import sys
import time
from math import comb
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEPTH = 100
KS = (1, 2, 3, 5, 10, 20, 30, 50)
METHODS = ("dense", "bm25", "hybrid")
LABELS = {"dense": "Dense (BGE + FAISS)", "bm25": "BM25", "hybrid": "Hybrid (RRF)"}
K_MAIN = 5


SEED = 142
RRF_C = 60
HOLDOUT_SIZE = 1000

def make_split(n_train, holdout_size=HOLDOUT_SIZE, seed=SEED):
    """Held-out TRAIN indices (first `holdout_size` of a seeded permutation; smaller holdouts are subsets)."""
    return sorted(np.random.default_rng(seed).permutation(n_train)[:holdout_size].tolist())


def clean_title(t):
    return re.sub(r"\s*\(.*?\)\s*", " ", t).strip().lower()


def rrf_fuse(rank_lists, k, c=RRF_C):
    scores = defaultdict(float)
    for ranks in rank_lists:
        for r, doc_id in enumerate(ranks):
            scores[doc_id] += 1.0 / (c + r + 1)
    return [d for d, _ in sorted(scores.items(), key=lambda x: -x[1])[:k]]


def hop_roles(example):
    """ANALYSIS ONLY (reads gold titles). Bridge questions where exactly one gold title is named in the
    question: that title is hop 1, the other is hop 2. Returns (hop1_title, hop2_title) or None."""
    if example.get("type") != "bridge":
        return None
    titles = list(dict.fromkeys(example["supporting_facts"]["title"]))
    if len(titles) != 2:
        return None
    q = example["question"].lower()
    flags = [len(clean_title(t)) >= 4 and clean_title(t) in q for t in titles]
    if sum(flags) != 1:
        return None
    i = flags.index(True)
    return titles[i], titles[1 - i]

def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(prediction, ground_truth):
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def f1_score(prediction, ground_truth):
    p, g = normalize_answer(prediction), normalize_answer(ground_truth)
    if p in ("yes", "no", "noanswer") and p != g:
        return 0.0
    if g in ("yes", "no", "noanswer") and p != g:
        return 0.0
    pt, gt = p.split(), g.split()
    same = sum((Counter(pt) & Counter(gt)).values())
    if same == 0:
        return 0.0
    pr, rc = same / len(pt), same / len(gt)
    return 2 * pr * rc / (pr + rc)


def clean_answer(text):
    text = text.strip().split("\n")[0].strip()
    text = re.sub(r"^\s*answer\s*[:\-]\s*", "", text, flags=re.I)
    return text.rstrip(". ").strip()


def extract_answer(value):
    """Accepts a bare answer string, a dict with 'answer', or a raw JSON reply such as the Qwen reader's
    {"answer": ..., "supporting_facts": ...}. 'PROMPT_TOO_LONG' counts as no answer."""
    if value is None:
        return ""
    if isinstance(value, dict):
        value = value.get("answer", "")
    text = str(value).strip()
    if text == "PROMPT_TOO_LONG":
        return ""
    if text.startswith("{"):
        try:
            return clean_answer(str(json.loads(text).get("answer", "")))
        except Exception:
            m = re.search(r'"answer"\s*:\s*"(.*?)"', text)
            if m:
                return clean_answer(m.group(1))
    return clean_answer(text)


def bootstrap_ci(values, n_boot=1000, seed=SEED):
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, len(arr), size=(n_boot, len(arr)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar_exact(a, b):
    """Two-sided exact McNemar test on paired 0/1 outcomes. Returns (a_only, b_only, p)."""
    a, b = np.asarray(a), np.asarray(b)
    x, y = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n = x + y
    if n == 0:
        return x, y, 1.0
    tail = sum(comb(n, i) for i in range(min(x, y) + 1))
    return x, y, min(1.0, 2 * tail / 2 ** n)


def normalise_example(raw):
    """Common shape for HF rows, original HotpotQA JSON records, or custom files."""
    sf = raw.get("supporting_facts", {"title": [], "sent_id": []})
    if isinstance(sf, list):                               # <------ OG format [[title, sent_id], ...]
        sf = {"title": [t for t, _ in sf], "sent_id": [i for _, i in sf]}
    qid = raw.get("id", raw.get("_id"))
    
    
    return {"id": str(qid), "question": raw["question"], "answer": raw.get("answer", ""),
            "type": raw.get("type", "unknown"), "level": raw.get("level", "unknown"), "supporting_facts": sf}


def load_examples_file(path):
    """JSON list or JSONL of HotpotQA-style records. Needs id, question, answer; supporting_facts/type/level optional
    (without supporting_facts, retrieval recall cannot be measured; answer scoring still works)."""
    text = open(path, encoding="utf-8").read()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(data, dict):
        data = data.get("data", list(data.values()))
    
    
    
    return [normalise_example(r) for r in data]


def guard_dev(confirmed, what, log_path="DEV_USAGE_LOG.txt"):
    """Dev must be touched deliberately and transparently: requires --confirm-final and logs every use."""
    if not confirmed:
        raise SystemExit("Refusing to use the Dev set without --confirm-final. Dev is for the final, frozen run only.")
    with open(log_path, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  Dev set used for: {what}\n")
    print(f"[!] Dev set in use ({what}); logged to {log_path}. Report this in the paper.")


def retrieve_rankings(rag, questions, depth=DEPTH, max_k=max(KS), batch=500):
    """Returns {method: [ranked doc-id lists]} and timing in seconds."""
    out = {m: [] for m in METHODS}
    timing = defaultdict(float)
   
    for s in range(0, len(questions), batch):
        qs = questions[s:s + batch]
        t = time.time(); d_ids, _ = rag.dense_ids(qs, depth); timing["dense"] += time.time() - t
        t = time.time(); b_ids, _ = rag.bm25_ids(qs, depth); timing["bm25"] += time.time() - t
        t = time.time()
        for d, b in zip(d_ids, b_ids):
            dl = [int(x) for x in d if x >= 0]
            bl = [int(x) for x in b if x >= 0]
            out["hybrid"].append(rrf_fuse([dl, bl], max_k))
            out["dense"].append(dl[:max_k])
            out["bm25"].append(bl[:max_k])
        timing["fusion"] += time.time() - t
    
    
    
    
    
    return out, dict(timing)


def compute_metrics(documents, examples, rankings, ks=KS):
    rows = []
    for qi, e in enumerate(examples):
        gold = set(e["supporting_facts"]["title"])
        roles = hop_roles(e)
        for m, lists in rankings.items():
            row = lists[qi]
            for k in ks:
                ret = {documents[i]["title"] for i in row[:k]}
                rec = {"id": e["id"], "type": e["type"], "level": e["level"], "method": m, "k": k,
                       "any": float(len(gold & ret) > 0), "both": float(gold <= ret),
                       "hop1": np.nan, "hop2": np.nan}
                if roles:
                    rec["hop1"] = float(roles[0] in ret)
                    rec["hop2"] = float(roles[1] in ret)
                rows.append(rec)
    
    return pd.DataFrame(rows)


def ci95(p, n):
    return 1.96 * np.sqrt(np.clip(p * (1 - p), 0, None) / np.maximum(n, 1))


def build_tables(df, out):
    g = df.groupby(["method", "k"])
    summary = g[["any", "both"]].mean().reset_index()
    summary["n"] = g.size().values
    summary["both_ci95"] = ci95(summary["both"], summary["n"])
    summary["any_ci95"] = ci95(summary["any"], summary["n"])
    summary.round(4).to_csv(f"{out}/retrieval_summary.csv", index=False)

    main = df[df.k == K_MAIN]
    by_type = main.groupby(["method", "type"])["both"].agg(["mean", "count"]).reset_index()
    by_type.insert(1, "group", "type")
    by_type = by_type.rename(columns={"type": "value"})
    by_level = main.groupby(["method", "level"])["both"].agg(["mean", "count"]).reset_index()
    by_level.insert(1, "group", "level")
    by_level = by_level.rename(columns={"level": "value"})
    pd.concat([by_type, by_level]).round(4).to_csv(f"{out}/retrieval_by_group.csv", index=False)

    hop = df.dropna(subset=["hop1"]).groupby(["method", "k"])[["hop1", "hop2"]].mean().reset_index()
    hop["n_questions"] = int(df.dropna(subset=["hop1"])["id"].nunique())
    hop.round(4).to_csv(f"{out}/hop_recall.csv", index=False)
   
   
    return summary, hop


def complementarity(df, k=K_MAIN):
    sub = df[df.k == k]
    p = sub[sub.method.isin(["dense", "bm25"])].pivot(index="id", columns="method", values="both")
    hyb = sub[sub.method == "hybrid"].set_index("id")["both"].reindex(p.index)
    d, b = p["dense"] == 1, p["bm25"] == 1
    res = {"both retrievers": int((d & b).sum()), "dense only": int((d & ~b).sum()),
           "BM25 only": int((~d & b).sum()), "neither": int((~d & ~b).sum()),
           "n": int(len(p)), "hybrid_both_recall": float(hyb.mean()),
           "oracle_union_both_recall": float((d | b).mean())}
    return res


def latex_table(summary, out, ks=(2, 5, 10)):
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{l" + "cc" * len(ks) + "}", r"\toprule",
             "Method & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{@{k}}}" for k in ks) + r" \\",
             " & " + " & ".join("Any & Both" for _ in ks) + r" \\", r"\midrule"]
    for m in METHODS:
        cells = []
        for k in ks:
            r = summary[(summary.method == m) & (summary.k == k)].iloc[0]
            cells += [f"{100 * r['any']:.1f}", f"{100 * r['both']:.1f}"]
        lines.append(LABELS[m] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Held-out recall@$k$ (\%): at least one (Any) or both (Both) gold paragraphs in the top $k$.}",
              r"\label{tab:retrieval}", r"\end{table}"]
    with open(f"{out}/table_retrieval.tex", "w") as f:
        f.write("\n".join(lines))


def save_fig(fig, out, name):
    fig.tight_layout()
    fig.savefig(f"{out}/{name}.png", dpi=200)
    fig.savefig(f"{out}/{name}.pdf")
    plt.close(fig)


def fig_recall_curves(summary, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, col, title in zip(axes, ["any", "both"], ["At least one gold paragraph", "Both gold paragraphs"]):
        for m in METHODS:
            s = summary[summary.method == m].sort_values("k")
            ax.plot(s["k"], s[col], marker="o", ms=3.5, label=LABELS[m])
            ax.fill_between(s["k"], s[col] - s[f"{col}_ci95"], s[col] + s[f"{col}_ci95"], alpha=0.12)
        ax.set_xscale("log"); ax.set_xticks(list(KS)); ax.set_xticklabels([str(k) for k in KS])
        ax.set_xlabel("k (retrieved paragraphs)"); ax.set_title(title, fontsize=10); ax.grid(alpha=0.3)
    
    axes[0].set_ylabel("Recall@k"); axes[0].legend(fontsize=8)
    
    save_fig(fig, out, "fig1_recall_curves")


def fig_by_group(df, out):
    main = df[df.k == K_MAIN]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, col in zip(axes, ["type", "level"]):
        t = main.groupby(["method", col])["both"].mean().unstack(col)
        n = main[main.method == "hybrid"].groupby(col).size()
        t = t.reindex(list(METHODS))
        x = np.arange(len(t.columns)); w = 0.26
        for i, m in enumerate(METHODS):
            ax.bar(x + (i - 1) * w, t.loc[m].values, w, label=LABELS[m])
        ax.set_xticks(x); ax.set_xticklabels([f"{c}\n(n={n[c]})" for c in t.columns], fontsize=8)
        ax.set_title(f"Both-gold recall@{K_MAIN} by question {col}", fontsize=10); ax.grid(axis="y", alpha=0.3)
    
    axes[0].set_ylabel(f"Both-gold recall@{K_MAIN}"); axes[0].legend(fontsize=8)
    
    save_fig(fig, out, "fig2_by_type_level")


def fig_complementarity(comp, out):
    cats = ["both retrievers", "dense only", "BM25 only", "neither"]
    vals = [comp[c] / comp["n"] for c in cats]
    fig, ax = plt.subplots(figsize=(6.2, 1.9))
    left = 0
    for c, v in zip(cats, vals):
        ax.barh([0], [v], left=left, label=f"{c} ({100 * v:.1f}%)")
        left += v
    ax.set_xlim(0, 1); ax.set_yticks([]); ax.set_xlabel(f"Share of held-out questions (both gold in top {K_MAIN})")
    
    ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.45))
    
    save_fig(fig, out, "fig3_complementarity")


def fig_hop(df, out):
    h = df.dropna(subset=["hop1"])
    if h.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    
    n = h["id"].nunique()
    
    for ax, col, title in zip(axes, ["hop1", "hop2"], ["Hop 1 (named in question)", "Hop 2 (reached via bridge)"]):
        for m in METHODS:
            s = h[h.method == m].groupby("k")[col].mean()
            ax.plot(s.index, s.values, marker="o", ms=3.5, label=LABELS[m])
        ax.set_xscale("log"); ax.set_xticks(list(KS)); ax.set_xticklabels([str(k) for k in KS])
        ax.set_xlabel("k"); ax.set_title(title, fontsize=10); ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"Recall@k (bridge questions, n={n})"); axes[0].legend(fontsize=8)
    save_fig(fig, out, "fig4_hop_recall")


def failure_cases(documents, examples, rankings, out, per_bucket=20):
    buckets = defaultdict(list)
    for qi, e in enumerate(examples):
        gold = set(e["supporting_facts"]["title"])
        hit = {}
        for m in METHODS:
            ret = [documents[i]["title"] for i in rankings[m][qi][:K_MAIN]]
            hit[m] = gold <= set(ret)
        ret_h = [documents[i]["title"] for i in rankings["hybrid"][qi][:K_MAIN]]
        rec = {"id": e["id"], "question": e["question"], "type": e["type"], "level": e["level"],
               "gold": sorted(gold), "hybrid_top": ret_h, "missing_in_hybrid": sorted(gold - set(ret_h))}
        if not hit["hybrid"]:
            buckets["hybrid_fails"].append(rec)
        if hit["dense"] and not hit["bm25"]:
            buckets["dense_only_wins"].append(rec)
        if hit["bm25"] and not hit["dense"]:
            buckets["bm25_only_wins"].append(rec)
    rng = np.random.default_rng(SEED)
    sampled = {}
    for name, rows in buckets.items():
        idx = rng.permutation(len(rows))[:per_bucket]
        sampled[name] = {"total": len(rows), "examples": [rows[i] for i in sorted(idx)]}
    with open(f"{out}/failure_cases.json", "w") as f:
        json.dump(sampled, f, indent=1)
    
    
    
    return {k: v["total"] for k, v in sampled.items()}


def build_short_prompt(question, docs):
    context = "\n".join(f"{d['title']}: {d['text']}" for d in docs)
    
    
    
    return ("Answer the multi-hop question using only the context below.\n"
            "Reply with the shortest possible answer (a name, date, number, place or yes/no). "
            "Do not explain. If the context is insufficient, give your best guess.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\nAnswer:")


def run_e2e(rag, examples, rankings, n, out, k=K_MAIN, model="mistral-small-latest", workers=4):
    subset = examples[:n]
    rows = []
    for m in METHODS:
        prompts = [build_short_prompt(e["question"], [rag.documents[i] for i in rankings[m][qi][:k]])
                   for qi, e in enumerate(subset)]

        def call(prompt):
            for attempt in range(5):
                try:
                    r = rag.client.chat.complete(model=model, temperature=0, max_tokens=64,
                                                 messages=[{"role": "user", "content": prompt}])
                    usage = getattr(r, "usage", None)
                    return r.choices[0].message.content, getattr(usage, "total_tokens", 0) or 0
                except Exception:
                    time.sleep(2 ** attempt)
            
            
            return "", 0

        t0 = time.time()
        with ThreadPoolExecutor(workers) as ex:
            outs = list(ex.map(call, prompts))
        preds = {e["id"]: clean_answer(o[0]) for e, o in zip(subset, outs)}
        em = np.mean([float(normalize_answer(preds[e["id"]]) == normalize_answer(e["answer"])) for e in subset])
        f1 = np.mean([f1_score(preds[e["id"]], e["answer"]) for e in subset])
        rows.append({"method": m, "k": k, "n": len(subset), "EM": round(float(em), 4), "F1": round(float(f1), 4),
                     "api_calls": len(prompts), "tokens": int(sum(o[1] for o in outs)),
                     "seconds": round(time.time() - t0, 1), "reader": model})
        with open(f"{out}/preds_{m}_k{k}.json", "w") as f:
            json.dump(preds, f)
    res = pd.DataFrame(rows)
    res.to_csv(f"{out}/e2e_results.csv", index=False)
    
    
    return res


def load_gold(args):
    if args.data == "file":
        if not args.data_file:
            raise SystemExit("--data file needs --data-file PATH")
        return load_examples_file(args.data_file)
    from datasets import load_dataset
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor")
    if args.data == "dev":
        guard_dev(args.confirm_final, "answer scoring")
        return [normalise_example(r) for r in ds["validation"]]
    train = ds["train"]
    idx = make_split(len(train), args.holdout)
    
    
    return [normalise_example(train[i]) for i in idx]


def load_predictions(path):
    text = open(path, encoding="utf-8").read()

    #JSONL in Except
    try:
        obj = json.loads(text)
    
    except json.JSONDecodeError:
        obj = {}
        for line in text.splitlines():
            if line.strip():
                r = json.loads(line)
                obj[str(r.get("id", r.get("_id")))] = r.get("answer", r.get("reply", ""))
    if isinstance(obj, dict) and isinstance(obj.get("answer"), dict):
        obj = obj["answer"]                                       # HotpotQA prediction form
    raw_too_long = sum(1 for v in obj.values() if str(v).strip() == "PROMPT_TOO_LONG")
    return {str(k): extract_answer(v) for k, v in obj.items()}, raw_too_long


def score_answers(args):
    names = args.names or [os.path.splitext(os.path.basename(p))[0] for p in args.predictions]
    if len(names) != len(args.predictions):
        raise SystemExit("--names must match the number of --predictions files")

    gold = load_gold(args)
    print(f"Scoring on {len(gold)} questions ({args.data})")

    rows, summary = [], []
    for name, path in zip(names, args.predictions):
        preds, too_long = load_predictions(path)
        missing = 0
        for e in gold:
            pred = preds.get(e["id"])
            if pred is None:
                missing += 1
                pred = ""
            rows.append({"name": name, "id": e["id"], "type": e["type"], "level": e["level"],
                         "pred": pred, "gold": e["answer"],
                         "em": exact_match(pred, e["answer"]), "f1": f1_score(pred, e["answer"])})
        d = pd.DataFrame([r for r in rows if r["name"] == name])
        em_lo, em_hi = bootstrap_ci(d["em"]); f1_lo, f1_hi = bootstrap_ci(d["f1"])
        summary.append({"name": name, "n": len(d), "missing_predictions": missing, "prompt_too_long": too_long,
                        "EM": round(d["em"].mean(), 4), "EM_lo": round(em_lo, 4), "EM_hi": round(em_hi, 4),
                        "F1": round(d["f1"].mean(), 4), "F1_lo": round(f1_lo, 4), "F1_hi": round(f1_hi, 4)})

    per_q = pd.DataFrame(rows)
    per_q.to_csv(f"{args.out}/answer_scores_per_question.csv", index=False)
    summ = pd.DataFrame(summary)
    summ.to_csv(f"{args.out}/answer_scores_summary.csv", index=False)

    groups = []
    for col in ("type", "level"):
        g = per_q.groupby(["name", col])[["em", "f1"]].agg(["mean", "count"]).reset_index()
        g.columns = ["name", "value", "EM", "n", "F1", "n_"]
        g.insert(1, "group", col)
        groups.append(g.drop(columns="n_"))
    pd.concat(groups).round(4).to_csv(f"{args.out}/answer_scores_by_group.csv", index=False)

    pair_rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a_ = per_q[per_q.name == names[i]].set_index("id")["em"]
            b_ = per_q[per_q.name == names[j]].set_index("id")["em"].reindex(a_.index)
            x, y, p = mcnemar_exact(a_.values, b_.values)
            pair_rows.append({"A": names[i], "B": names[j], "A_only_correct": x, "B_only_correct": y, "p_value": p})
    if pair_rows:
        pd.DataFrame(pair_rows).to_csv(f"{args.out}/answer_pairwise_mcnemar.csv", index=False)

    print(summ.to_string(index=False))
    if pair_rows:
        print("\nPaired exact McNemar on EM:\n", pd.DataFrame(pair_rows).to_string(index=False))


def load_rag_class(spec):
    """Accepts a module name (rag_pipeline) OR a path to the script (.\\structure\\src\\rag_pipeline.py)."""
    if spec.endswith(".py") or os.sep in spec or "/" in spec:
        path = os.path.abspath(spec)
        sys.path.insert(0, os.path.dirname(path))          
        spec = os.path.splitext(os.path.basename(path))[0]
    return importlib.import_module(spec).RagPipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rag-module", default="rag_pipeline", help="RAG module name or path to its .py file")
    ap.add_argument("--holdout", type=int, default=HOLDOUT_SIZE)
    ap.add_argument("--data", choices=["heldout", "dev", "file"], default="heldout",
                    help="heldout = slice of TRAIN (default); dev = final Dev run (needs --confirm-final); file = your own data")
    ap.add_argument("--data-file", default=None, help="JSON/JSONL of HotpotQA-style records (with --data file)")
    ap.add_argument("--confirm-final", action="store_true", help="acknowledge use of the Dev set (logged)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--e2e", type=int, default=0, help="end-to-end questions per method (0 = skip; uses API)")
    ap.add_argument("--predictions", nargs="+", default=None, help="MODE 2: score these answer-prediction files")
    ap.add_argument("--names", nargs="+", default=None, help="labels for the prediction files")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.predictions:
        score_answers(args)
        return

    rag = load_rag_class(args.rag_module)()
    rag.initialise()
    if args.data == "heldout":
        train = rag.data_loader.train_data
        idx = make_split(len(train), args.holdout)
        examples = [normalise_example(train[i]) for i in idx]
        with open(f"{args.out}/holdout_ids.json", "w") as f:
            json.dump([e["id"] for e in examples], f)
    elif args.data == "dev":
        guard_dev(args.confirm_final, "retrieval evaluation")
        examples = [normalise_example(r) for r in rag.data_loader.validation_data]
    else:
        if not args.data_file:
            raise SystemExit("--data file needs --data-file PATH")
        examples = load_examples_file(args.data_file)

    no_gold = sum(1 for e in examples if not e["supporting_facts"]["title"])
    if no_gold:
        raise SystemExit(f"{no_gold} questions have no supporting_facts, so retrieval recall can't be measured. "
                         "Add supporting_facts, or use --predictions for answer-only scoring.")
    print(f"Data: {args.data} | questions: {len(examples)} | corpus N = {len(rag.documents)}")
    rankings, timing = retrieve_rankings(rag, [e["question"] for e in examples])
    for m, lists in rankings.items():
        with open(f"{args.out}/retrieved_{m}.json", "w") as f:
            json.dump({e["id"]: lists[i] for i, e in enumerate(examples)}, f)

    df = compute_metrics(rag.documents, examples, rankings)
    df.to_csv(f"{args.out}/retrieval_per_question.csv", index=False)

    summary, hop = build_tables(df, args.out)
    comp = complementarity(df)
    pd.DataFrame([comp]).to_csv(f"{args.out}/complementarity.csv", index=False)
    latex_table(summary, args.out)
    fig_recall_curves(summary, args.out)
    fig_by_group(df, args.out)
    fig_complementarity(comp, args.out)
    fig_hop(df, args.out)
    buckets = failure_cases(rag.documents, examples, rankings, args.out)

    cfg = {"seed": SEED, "data": args.data, "n_questions": len(examples), "corpus_size": len(rag.documents), "ks": list(KS),
           "rrf_c": RRF_C, "depth": DEPTH, "timing_seconds": {k: round(v, 2) for k, v in timing.items()},
           "failure_bucket_sizes": buckets}
    with open(f"{args.out}/run_config.json", "w") as f:
        json.dump(cfg, f, indent=2)

    print(summary[summary.k.isin([2, 5, 10, 30, 50])].round(3).to_string(index=False))
    print("\nComplementarity @", K_MAIN, comp)
    print("\nHop recall (bridge, roles defined):\n", hop[hop.k.isin([5, 10])].round(3).to_string(index=False))
    print("\nTiming (s):", cfg["timing_seconds"])

    if args.e2e > 0:
        print(run_e2e(rag, examples, rankings, args.e2e, args.out).to_string(index=False))


if __name__ == "__main__":
    main()