

# HES-RAG Pipeline

# [1] Candidate Gen. : BM25 + (FAISS) fused with Reciprocal rank 
# [2] Heuristic Evaluation : Hand-designed ( cheap comp. ) features per question,cand. pair
# [3] Supervised Evaluator : Small classifier trained on TRAIN question ( gold-title label ) 
#   ^^^... Scores each candidate - top@k predicted (relevance) go to reader



### Dev Note : Include bm25_ids(questions, k) 

import json
import os 
import re  # RegEx
from collections import defaultdict

from evaluation_baselines import SEED, make_split, clean_title, toks, rrf_fuse, hop_roles, normalize_answer, f1_score,clean_answer,normalise_Example, load_examples_file, guard_dev)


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
FEATURE_GROUPS = {
    "retrieval": ["rrf", "log_dense_rank", "log_bm25_rank", "dense_score", "bm25_score_norm", "log_pool_pos"],
    "lexical": ["title_in_question", "title_token_overlap", "question_coverage", "log_text_len"],
    "bridge": ["mentioned_by_top", "mentions_top"],
}

# Beter variants made in EVALUATION_BASELINES.py

# tokenise string
def toks(s):
    return re.findall(r"[a-z0-9]+", s.lower())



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

## WIP ( CLASS HESRetrieve to be done )

class HESRetriever:
    def __init__(self, rag, depth=50, pool=15, n_anchors=3):
        self.rag = rag
        self.depth = depth 
        self.pool = pool 
        self.n_anchors = n_anchors

        self._ct = {}  # Caching misc. 
    
    # Create dictionary for caching system
    def _clean(self, doc_id):
        if doc_id not in self._ct:
            self._ct[doc_id] = clean_title(self.rag.documents[doc_id]["title"])

        return self._ct[doc_id]

    # Candidate gen : BM25 + dense, RRF 
    def candidates(self, questions):
        d_ids, d_sc = self.rag.dense_ids(questions, self.depth)
        b_ids, b_sc = self.rag.bm25_ids(questions, self.depth)




def main():
    import joblib
    from rag_pipeline import RagPipeline

    rag = RagPipeline()
    rag.initialise()

    train = rag.data_loader.train_data


if __name__ == "__main__":
    main()