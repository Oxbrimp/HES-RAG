

# HES-RAG Pipeline

# [1] Candidate Gen. : BM25 + (FAISS) fused with Reciprocal rank 
# [2] Heuristic Evaluation : Hand-designed ( cheap comp. ) features per question,cand. pair
# [3] Supervised Evaluator : Small classifier trained on TRAIN question ( gold-title label ) 
#   ^^^... Scores each candidate - top@k predicted (relevance) go to reader



### Dev Note : Include bm25_ids(questions, k) 

import json
import os 
import re  # RegEx
from collections import defaultdict, Counter

from evaluation_baselines import (SEED,RRF_C,HOLDOUT_SIZE,clean_title,normalize_answer,f1_score,clean_answer,normalise_example,guard_dev)

import numpy as np 

import argparse
import csv
import importlib
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np


SEED = 142 # For consistency
RRF_C = 60


# Test
STOP = {"the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or", "is", "was", "are", "were", "by",
        "with", "as", "that", "which", "who", "what", "when", "where", "how", "did", "does", "do", "from",
        "his", "her", "its", "their", "he", "she", "it", "this", "these", "those", "be", "been", "has", "have",
        "had", "both", "also", "than", "then", "name", "known", "born"}

FEATURE_NAMES = [
    "rrf", "log_dense_rank", "log_bm25_rank", "dense_score", "bm25_score_norm", "log_pool_pos",   # retrieval
    "title_in_question", "title_token_overlap", "question_coverage", "log_text_len",               # lexical
    "mentioned_by_top", "mentions_top",                                                            # bridge
]

## VARIANTS OF HES-RAG
VARIANTS = {
    "hes_ret": ("retrieval",),
    "hes_lex": ("retrieval", "lexical"),
    "hes": ("retrieval", "lexical", "bridge"),
}

FEATURE_GROUPS = {
    "retrieval": ["rrf", "log_dense_rank", "log_bm25_rank", "dense_score", "bm25_score_norm", "log_pool_pos"],
    "lexical": ["title_in_question", "title_token_overlap", "question_coverage", "log_text_len"],
    "bridge": ["mentioned_by_top", "mentions_top"],
}

# Beter variants made in EVALUATION_BASELINES.py

# tokenise string
def tokens(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


def clean_title(title):
    return re.sub(r"\s*\(.*?\)\s*", " ", str(title)).strip().lower()

def as_text(document):
    text = document.get("text", "")
    if isinstance(text, list):
        return " ".join(map(str, text))
    return str(text)
def gold_titles(example):
    facts = example.get("supporting_facts") or {}
    if isinstance(facts, dict):
        return set(facts.get("title", []))
    return {pair[0] for pair in facts}


def question_id(example):
    value = example.get("id", example.get("_id"))
    if value is None:
        raise ValueError("Question is missing id/_id")
    return str(value)


def load_rag(spec):
    if spec.endswith(".py") or "/" in spec or "\\" in spec:
        path = Path(spec).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        sys.path.insert(0, str(path.parent))
        module_spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[path.stem] = module
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(spec)
    return module.RagPipeline()


def split_indices(n, holdout_size, ranker_train_size):
    if holdout_size < 1 or ranker_train_size < 1:
        raise ValueError("holdout and ranker-train must be positive")
    if holdout_size + ranker_train_size > n:
        raise ValueError(f"Need {holdout_size + ranker_train_size} TRAIN rows, only {n} available")
    perm = np.random.default_rng(SEED).permutation(n)
    return sorted(perm[:holdout_size].tolist()), sorted(perm[holdout_size:holdout_size + ranker_train_size].tolist())


def write_json(path, value):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(value, file, indent=2)


def write_csv(path, rows, fields):
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)




"""
# Filter
def clean_title(t):
    return re.sub(r"\s*\(.*?\)\s*", " ", t).strip().lower()



def rrf_fuse(rank_lists, k, c=RRF_C):
    scores = defaultdict(float)

    for ranks in rank_lists:
        for r, doc_id in enumerate(ranks):
            scores[doc_id] += 1.0 / (c + r + 1)

    return [d for d, _ in sorted(scores.items(), key=lambda x: -x[1])[:k]]
"""

"""
def column_indices(groups):

    names = [n for g in groups for n in FEATURE_GROUPS[g]]


    return [FEATURE_NAMES.index(n) for n in names]

def to_reader_row(example, docs):
    return {"id" : example["id"], "question" : example["question"],
            "paragraphs" : [{"title" : d["title"], "sentences" : d["sentences"]} for d in docs]}


def parse_reply(reply):
    try:
        return str(json.loads(reply).get("answer", "")).strip()
    except Exception:
        m = re.search(r'"answer"\s*:\s*"(.*?)"', reply)
        return m.group(1) if m else ""


def make_split(n_train, holdout_size=750, ranker_train_size=150000, seed=SEED):
    perm = np.random.default_rng(seed).permutation(n_train)

    holdout = sorted(perm[:holdout_size].tolist())
    ranker_train = sorted(perm[holdout_size:holdout_size + ranker_train_size].tolist())

    return holdout, ranker_train
"""

## CLASS HESRetrieve to be done

class HESRetriever:
    def __init__(self, rag, depth=100, pool=15, n_anchors=3):
        self.rag = rag
        self.depth = depth
        self.pool = pool
        self.anchors = n_anchors

        # Cache cleaned document titles.
        self.title_cache = {} # Caching misc. 
    
    def title(self, doc_id):
            if doc_id not in self.title_cache:
                self.title_cache[doc_id] = clean_title(self.rag.documents[doc_id]["title"])
            return self.title_cache[doc_id]

    def candidates(self, questions):
        dense_ids, dense_scores = self.rag.dense_ids(questions, self.depth)
        bm25_ids, bm25_scores = self.rag.bm25_ids(questions, self.depth)
        
        if len(dense_ids) != len(questions) or len(bm25_ids) != len(questions):
            raise ValueError("Retriever returned the wrong number of question rows")
        output = []
        
        for di, ds, bi, bs in zip(dense_ids, dense_scores, bm25_ids, bm25_scores):
            dense = {int(i): (rank, float(score)) for rank, (i, score) in enumerate(zip(di, ds)) if 0 <= int(i) < len(self.rag.documents)}
            bm25 = {int(i): (rank, float(score)) for rank, (i, score) in enumerate(zip(bi, bs)) if 0 <= int(i) < len(self.rag.documents)}
            bm_values = [value for _, value in bm25.values()]
            bm_min, bm_max = (min(bm_values), max(bm_values)) if bm_values else (0.0, 0.0)
            rows = []
            
            for doc_id in dense.keys() | bm25.keys():
                dr, dscore = dense.get(doc_id, (self.depth, 0.0))
                br, bscore = bm25.get(doc_id, (self.depth, 0.0))
                rrf = ((1 / (RRF_C + dr + 1)) if doc_id in dense else 0.0) + ((1 / (RRF_C + br + 1)) if doc_id in bm25 else 0.0)
                bm_norm = (bscore - bm_min) / (bm_max - bm_min) if doc_id in bm25 and bm_max > bm_min else 0.0
                rows.append({"doc_id": doc_id, "d_rank": dr, "b_rank": br, "d_score": dscore, "b_score": bm_norm, "rrf": rrf})
            rows.sort(key=lambda row: (-row["rrf"], row["doc_id"]))
            output.append(rows)
        
        return output

    def features(self, question, pool):
        
        question_lower = question.lower()
        question_tokens = set(tokens(question)) - STOP
        anchors = pool[:self.anchors]
        
        anchor_text = [(a["doc_id"], as_text(self.rag.documents[a["doc_id"]]).lower()) for a in anchors]
        anchor_titles = [(a["doc_id"], self.title(a["doc_id"])) for a in anchors]
        features = []
        
        for position, candidate in enumerate(pool):
            doc_id = candidate["doc_id"]
            title = self.title(doc_id)
            text = as_text(self.rag.documents[doc_id]).lower()
            title_tokens = set(tokens(title))
            text_tokens = set(tokens(text))
            features.append([
                candidate["rrf"], math.log1p(candidate["d_rank"]),
                math.log1p(candidate["b_rank"]), candidate["d_score"],
                candidate["b_score"], math.log1p(position),
                float(len(title) >= 4 and title in question_lower),
                len(title_tokens & question_tokens) / max(1, len(title_tokens)),
                len(text_tokens & question_tokens) / max(1, len(question_tokens)),
                math.log1p(len(text_tokens)),
                float(len(title) >= 4 and any(title in anchor for aid, anchor in anchor_text if aid != doc_id)),
                float(any(len(atitle) >= 4 and atitle in text for aid, atitle in anchor_titles if aid != doc_id)),
            ])
        
        
        
        return np.asarray(features, dtype=np.float32).reshape(-1, len(FEATURE_NAMES))

    def prepare(self, examples, batch=128):
        prepared = []
        for start in range(0, len(examples), batch):
            chunk = examples[start:start + batch]
            for example, candidates in zip(chunk, self.candidates([e["question"] for e in chunk])):
                pool = candidates[:self.pool]
                # Keep the full remaining RRF ranking, not only the next top-k positions.
                tail = candidates[self.pool:]
                prepared.append((pool, self.features(example["question"], pool), tail))
            print(f"Prepared {min(start + batch, len(examples))}/{len(examples)} questions", flush=True)
        
        
        return prepared

    def training_pairs(self, examples, prepared):
        arrays, labels = [], []
        for example, (pool, features, _) in zip(examples, prepared):
            gold = gold_titles(example)
            if not gold:
                raise ValueError(f"Missing gold supporting titles for {question_id(example)}")
            if len(pool):
                arrays.append(features)
                labels.extend(int(self.rag.documents[row["doc_id"]]["title"] in gold) for row in pool)
        if not arrays:
            raise ValueError("No candidate training pairs generated")
        
        
        return np.vstack(arrays), np.asarray(labels, dtype=np.int8)

    @staticmethod
    def rank(prepared, model=None, columns=None, top=50):
        output = []
        
        for pool, features, tail in prepared:
            if model is None or not pool:
                order = list(range(len(pool)))
            
            else:
                probabilities = model.predict_proba(features[:, columns])[:, 1]
                order = np.argsort(-probabilities, kind="stable").tolist()
            
            ids = [pool[i]["doc_id"] for i in order]
            ids.extend(row["doc_id"] for row in tail)
            output.append(ids[:top])
        
        return output


def train_variant(X, y, groups):

    from sklearn.ensemble import HistGradientBoostingClassifier

    # Convert feature names into numerical indices.
    columns = [
        FEATURE_NAMES.index(feature_name)
        for group in groups
        for feature_name in FEATURE_GROUPS[group]
    ]

    model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.1,
        random_state=SEED
    )

    model.fit(X[:, columns], y)

    return model, columns


def recall_rows(documents, examples, rankings, ks):
    rows = []
    for name, lists in rankings.items():
        
        for k in ks:
            any_hits, both_hits = [], []
            
            for example, ids in zip(examples, lists):
                gold = gold_titles(example)
                
                if not gold:
                    raise ValueError(f"Missing gold titles for {question_id(example)}")
                
                retrieved = {documents[i]["title"] for i in ids[:k]}
                any_hits.append(int(bool(gold & retrieved)))
                both_hits.append(int(gold.issubset(retrieved)))
            
            rows.append({"method": name, "k": k, "n": len(examples), "any": float(np.mean(any_hits)), "both": float(np.mean(both_hits))})
    return rows


def normalise_answer(value):
    import string
    
    value = str(value).lower()
    value = "".join(c for c in value if c not in string.punctuation)
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    
    return " ".join(value.split())


def answer_f1(pred, gold):
    p, g = normalise_answer(pred), normalise_answer(gold)
    
    if (p in ("yes", "no", "noanswer") or g in ("yes", "no", "noanswer")) and p != g:
        return 0.0
    pc, gc = Counter(p.split()), Counter(g.split())
    common = sum((pc & gc).values())
    
    if not common:
        return 0.0
    
    precision = common / sum(pc.values())
    recall = common / sum(gc.values())
    
    return 2 * precision * recall / (precision + recall)


def run_mistral_e2e(rag, examples, rankings, limit, k, output_dir):
    
    if limit > len(examples):
        raise ValueError("--e2e cannot exceed evaluated question count")
    rows = []
    
    for name, lists in rankings.items():
        predictions = {}
        start = time.time()
        
        for example, ids in zip(examples[:limit], lists[:limit]):
            context = "\n".join(f"{rag.documents[i]['title']}: {as_text(rag.documents[i])}" for i in ids[:k])
            prompt = ("Answer using the context. Give only the shortest answer, without explanation. "
                    "If insufficient, give your best guess.\n\nContext:\n" + context +
                    "\n\nQuestion: " + example["question"] + "\nAnswer:")
            response = rag.client.chat.complete(model="mistral-small-latest", temperature=0, max_tokens=64,
                                                messages=[{"role": "user", "content": prompt}])
            predictions[question_id(example)] = str(response.choices[0].message.content).strip().splitlines()[0].strip()
        write_json(output_dir / f"preds_{name}_k{k}.json", predictions)
        em = [float(normalise_answer(predictions[question_id(e)]) == normalise_answer(e["answer"])) for e in examples[:limit]]
        f1 = [answer_f1(predictions[question_id(e)], e["answer"]) for e in examples[:limit]]
        rows.append({"method": name, "n": limit, "k": k, "EM": float(np.mean(em)), "F1": float(np.mean(f1)), "seconds": round(time.time() - start, 1)})
    write_csv(output_dir / "hes_e2e_mistral.csv", rows, ["method", "n", "k", "EM", "F1", "seconds"])


def export_rankings(output_dir, examples, rankings):
    
    for name, lists in rankings.items():
        filename = "retrieved_hybrid_pool_order.json" if name == "hybrid_rrf" else f"retrieved_{name}.json"
        write_json(output_dir / filename, {question_id(e): ids for e, ids in zip(examples, lists)})


## HES-RAG MAIN Startup. 
def main():
    
    parser = argparse.ArgumentParser(description="HES-RAG hybrid supervised reranking")
    parser.add_argument("--rag-module", default="rag_pipeline")
    parser.add_argument("--out", default="results_hes")
    
    parser.add_argument("--data", choices=("heldout", "dev"), default="heldout")
    parser.add_argument("--confirm-final", action="store_true")
    parser.add_argument("--holdout", type=int, default=1000)
    parser.add_argument("--ranker-train", type=int, default=20000)
    parser.add_argument("--depth", type=int, default=100)
    
    parser.add_argument("--pool", type=int, default=15)
    parser.add_argument("--top", type=int, default=50)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--model-in", help="Frozen ranker bundle for dev")
    parser.add_argument("--e2e", type=int, default=0, help="Optional Mistral calls per variant (NOT Qwen)")
    
    parser.add_argument("--k", type=int, default=5, help="Reader context size for --e2e")
    args = parser.parse_args()
    
    if min(args.holdout, args.ranker_train, args.depth, args.pool, args.top, args.batch, args.k) < 1 or args.e2e < 0:
        parser.error("sizes must be positive and --e2e nonnegative")
    
    if args.pool > args.top:
        parser.error("--top must be >= --pool")
    
    if args.data == "dev" and (not args.confirm_final or not args.model_in):
        parser.error("dev requires --confirm-final and --model-in (frozen trained model)")
    
    if args.data == "heldout" and args.model_in:
        parser.error("--model-in is reserved for frozen dev evaluation")
    
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.data == "dev":
        with open("DEV_USAGE_LOG.txt", "a", encoding="utf-8") as file:
            file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} HES dev export/evaluation\n")
    
    import joblib
    
    rag = load_rag(args.rag_module)
    rag.initialise()
    retriever = HESRetriever(rag, args.depth, args.pool)
    
    if args.data == "heldout":
        train = rag.data_loader.train_data
        heldout_indices, ranker_indices = split_indices(len(train), args.holdout, args.ranker_train)
        examples = [train[i] for i in heldout_indices]
        ranker_examples = [train[i] for i in ranker_indices]
        write_json(output_dir / "holdout_ids.json", [question_id(e) for e in examples])
        print("Preparing ranker training pairs")
        prepared_train = retriever.prepare(ranker_examples, args.batch)
        X, y = retriever.training_pairs(ranker_examples, prepared_train)
        if len(np.unique(y)) < 2:
            raise ValueError("Ranker needs both positive and negative training labels")
        print(f"Training on {len(X)} candidate pairs; {int(y.sum())} positive")
        models = {name: train_variant(X, y, groups) for name, groups in VARIANTS.items()}
        joblib.dump({"model": models["hes"][0], "columns": models["hes"][1],
                     "pool": args.pool, "depth": args.depth, "features": FEATURE_NAMES,
                     "seed": SEED, "holdout": args.holdout}, output_dir / "hes_ranker.joblib")
    
    else:
        bundle = joblib.load(args.model_in)  # Only load joblib files you trust.
        if bundle["pool"] != args.pool or bundle["depth"] != args.depth or tuple(bundle["features"]) != FEATURE_NAMES:
            raise ValueError("Frozen ranker pool/depth/feature configuration mismatch")
        examples = list(rag.data_loader.validation_data)


        models = {"hes": (bundle["model"], bundle["columns"])}


    if not examples:
        
        raise ValueError("No evaluation examples")
    
    if len({question_id(e) for e in examples}) != len(examples):
        
        raise ValueError("Duplicate question IDs")
    
    print(f"Preparing {len(examples)} evaluation questions")
    
    prepared = retriever.prepare(examples, args.batch)
    rankings = {"hybrid_rrf": retriever.rank(prepared, top=args.top)}
    
    for name, (model, columns) in models.items():
        rankings[name] = retriever.rank(prepared, model, columns, args.top)
    
    export_rankings(output_dir, examples, rankings)
    ks = sorted({k for k in (1, 2, 3, 5, 10, 20, 30, 50, args.pool) if k <= args.top})
    rows = recall_rows(rag.documents, examples, rankings, ks)
    write_csv(output_dir / "hes_metrics.csv", rows, ["method", "k", "n", "any", "both"])
    write_json(output_dir / "hes_run_config.json", {"seed": SEED, "data": args.data,
               "holdout": args.holdout, "ranker_train": args.ranker_train if args.data == "heldout" else None,
               "n_questions": len(examples), "corpus_size": len(rag.documents), "pool": args.pool,
               "depth": args.depth, "top": args.top, "ks": ks, "features": FEATURE_NAMES})
    
    for row in rows:
        if row["k"] == args.k:
    
            print(f"{row['method']:12s} both@{args.k}={row['both']:.3f} any@{args.k}={row['any']:.3f}")
    
    if args.e2e:
        run_mistral_e2e(rag, examples, rankings, args.e2e, args.k, output_dir)
    
    print(f"Saved outputs to {output_dir.resolve()}")




if __name__ == "__main__":
    main()