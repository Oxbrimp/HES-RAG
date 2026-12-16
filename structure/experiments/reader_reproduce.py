# Reproduces the held-out evaluation of a fine-tuned reader adapter (default 5k_mix80)
# run from the repo root: python -m structure.experiments.reader_reproduce [adapter name]
#
# GPU: runs the adapter on 500 held-out questions per condition, writes results to reproduced/<run>/
#   (needs requirements-gpu.txt)
# no GPU: too slow on a CPU, so prints the saved results from tuning/runs/<run>/eval instead
import sys

import pandas as pd
import torch

from structure.src.reader import config
from structure.src.reader.evaluate import evaluate, read_results, summarise

name = sys.argv[1] if len(sys.argv) > 1 else config.DEFAULT_ADAPTER
run = f"reader_{name}_s55"

if torch.cuda.is_available():
    from transformers import AutoTokenizer
    from structure.src.reader import data

    prepared_dir = "reproduced/prepared"
    train, _ = data.load_hotpot()
    data.prepare(train, AutoTokenizer.from_pretrained(config.BASE_MODEL), prepared_dir)
    evaluate(config.adapter_repo(name), run, f"reproduced/{run}",
             [f"{prepared_dir}/heldout_{condition}.jsonl" for condition in ["both", "one"]], limit=500)
else:
    print("NO NVIDIA GPU found. Too slow on CPU - using saved results of {run} instead (no model is run).")
    summaries = []
    for condition in ["both", "one"]:
        results = read_results(f"tuning/runs/{run}/eval/eval_{run}_heldout_{condition}.csv")
        summaries.append(summarise(results, tag=run, data=f"heldout_{condition}"))
    print(pd.DataFrame(summaries).set_index("data").drop(columns="tag").T.round(3))
