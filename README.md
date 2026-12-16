# HES-RAG : Heuristic Evaluated Supervised Retrieval-Augmented Generation

**Execution Instructions** 
* Please refer to this section for a comprehensive guide on how to test our system in the same fashion of the paper

# 1. Create & Activate a Virtual Environment

**Windows**
```
python3 -m venv env
.\env\Scripts\activate
```
**Mac / Linux**
```
python3 -m venv env
source env/bin/activate
```

# 2. Install Dependencies
* While inside your virutal environment at the root of the directory, please run the following : 

**Windows**
```
pip install -r .\requirements.txt
```
**Mac / Linux**
```
pip install -r requirements.txt
```

# 3. To configure the Mistral API (optional step & only needed for answer generation)
* A mistral key is required when generating answers using a Mistral System, though Qwen is heavily used in this architecture too. 
* Retrieval-only evaluation shouldn't require an API key

**Windows**
```
$env:MISTRAL_API_KEY = "API_KEY_HERE_PLEASE"
```
**Mac / Linux**
```
export MISTRAL_API_KEY="API_KEY_HERE_PLEASE"
```
Mistral is only invoked when answer generation is explicitly requested, such as through the --e2e argument.

# 3.5. Quick File Retrieval
* As a **quality of life step**, you can skip the long waiting times for generating the data and use the **already uploaded** data from **huggingface**


* Just as a reference, to upload data to Huggingface, we used : 
```
python .\structure\miscellaneous\huggingface_uploader.py upload --repo Oxbrimp/hes-rag-hotpotqa-cache
```
* please note, proper authentication is needed when uploading to said directory, if you wish to upload to your own, please change my username **Oxbrimp**, to your corresponding HF username.

* And we **downloaded** then **verified** their existence using : 

**windows**
```
python .\structure\miscellaneous\huggingface_uploader.py download --repo Oxbrimp/hes-rag-hotpotqa-cache
```
```
python .\structure\miscellaneous\huggingface_uploader.py verify
```

**Mac / Linux**
```
python structure/miscellaneous/huggingface_uploader.py download --repo Oxbrimp/hes-rag-hotpotqa-cache --force
```
```
python structure/miscellaneous/huggingface_uploader.py verify
```

* *we advise, before running (4), to run the verify and ensure you have **all** valid files in your directory*

**NOTE : By doing this step, and then running (4), it will substantially speed up the process, for you would already have the required files within the directory; the system will no longer need to generate them**



# 4. Standard RAG Evaluation
* To evaluate dense retrieval using BM25 & the Hybrid RRF using 1,000 held-out HotpotQA Train questions please run the following : 

**Windows**
```
python .\structure\src\evaluation_baselines.py --rag-module .\structure\src\rag_pipeline.py --data heldout --holdout 1000 --out .\Standard_RAG_Evaluation\                        
```

**Mac / Linux**
```
python structure/src/evaluation_baselines.py --rag-module structure/src/rag_pipeline.py --data heldout --holdout 1000 --out Standard_RAG_Evaluation
```
**If you are having problems running the above on Mac / Linux**
* **then please run the following, then try again:**
```
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
```

- If you include the '--e2e' argument, MISTRALai will be used in Tandem 
- Please note : If you receive an error : Ie : "No datasets import available", this means you need to re-enter your virtual environment, this can be done at step **(1)**
- If you have already ran this pipeline before, the **cached** documents will be used to re-run evaluation.

* Running this code will generate the following documents :
- retrieval_summary.csv
- retrieval_per_question.csv
- retrieval_by_group.csv
- hop_recall.csv
- complementarity.csv
- failure_cases.json
- retrieved_dense.json
- retrieved_bm25.json
- retrieved_hybrid.json
- holdout_ids.json
- Retrieval figures in PNG/PDF format
**Results are saved to standard_rag_evaluation/.**


# 5. HES-RAG Evaluation
* To train the supervised HES re-ranker using 20,000 training questions and evaluate on the same 1,000 held-out questions. Please run the following code : 

**Windows**
```
python .\structure\src\hybrid_pipeline.py --rag-module .\structure\src\rag_pipeline.py --data heldout --holdout 1000 --ranker-train 20000 --depth 100 --pool 15 --top 50 --out Hes_RAG_Evaluation   
```

**Mac / Linux**
```
python structure/src/hybrid_pipeline.py --rag-module structure/src/rag_pipeline.py --data heldout --holdout 1000 --ranker-train 20000 --depth 100 --pool 15 --top 50 --out Hes_RAG_Evaluation   
```

* This pipeline will evaluate four retrieval configurations **ablation considered here** : 
- The **hybrid RRF baseline**
- The **HES-Ret** : Retrieval features (only)
- The **HES-Lex** : Retrieval and Lexical Features
- The **HES-Full** : The full Retrieval, Lexical and Bridge Features

* Running this code will generate the following documents : 
- retrieved_hybrid_pool_order.json
- retrieved_hes_ret.json
- retrieved_hes_lex.json
- retrieved_hes.json
- hes_metrics.csv
- hes_run_config.json
- holdout_ids.json
- Trained HES classifier checkpoints (.joblib)
**Results are saved to Hes_RAG_evaluation/.**


*Please note: We heavily advise running these on a workstation with an available GPU for speed, however, the program is suited to run on CPU-only systems too*

# 6. To Generate HES-RAG Figures and Ablation Results
* Once the figures have been created, please run the following to generate additional metrics / figures
**Windows**
```
python .\Hes_RAG_Evaluation\hes_diagram_generator.py
```
**Mac / Linux**
```
python Hes_RAG_Evaluation/hes_diagram_generator.py
```

* Running this code will generate the following documents :
- hes_recall_curves.png
- hes_recall_curves.pdf
- hes_recall_at_5.png
- hes_recall_at_5.pdf
- hes_ablation_results.csv
- hes_feature_contributions.csv
- hes_recall_k_results.csv


# 7. Confirmation of evaluation reproducibility
* To confirm reproducibility between the experiments, for both Standard RAG and HES-RAG, they should use the same 1,000 held-out questions
* We attain this result by using NumPy's random generator with Seed 142
* For you to **verify yourself** that this is the case, please run the following code : 

```
python -c "import json; a=json.load(open('standard_rag_evaluation/holdout_ids.json')); b=json.load(open('hes_rag_evaluation/holdout_ids.json')); print('Identical:', a==b, 'Questions:', len(a))"
```

* Expected Output would be : 'Identical: True Questions: 1000'


# 8. Fine-tuned LLM Reader (Qwen3-4B + LoRA)
* The reader answers a HotpotQA question from the top five retrieved paragraphs and returns one JSON object, `{"answer": "...", "supporting_facts": [[paragraph, sentence], ...]}` (paragraphs numbered from 1, sentences from 0).
* Base model `unsloth/Qwen3-4B-Instruct-2507` in 4-bit, with a LoRA adapter (r=16, alpha=16, all attention and MLP projections), 1 epoch, learning rate 2e-4, seed 55.
* Six adapters: two sizes (2k, 5k training questions) and three evidence mixes. `mix80` means 80% of the questions keep both gold paragraphs, 15% one and 5% none (missing evidence on purpose, as in RAFT), filled up with distractor paragraphs. `mix50` is 50/40/10, `mix100` is 100/0/0. They are public on Hugging Face as `e-p-i-t-o-m-e/reader-<size>-<mix>-s55`, no token is needed.
* Data: held-out set of 1,000 hard train questions (the dev set is all hard), training on 2,000 or 5,000 other train questions. The dev set is not used for training or model choice.
* Code: `structure/src/reader/`. Saved results: `tuning/runs/<run>/eval/`.

**Notebooks** (each has a cell table at the top; `K-` cells run only on Kaggle, `L-` cells only locally, the others in both)
* `reader_evaluation/reader_models_comparison.ipynb`: **local, CPU, seconds.** Reads the saved per-question results of the zero-shot baseline and the six adapters (500 held-out questions each) and redraws the comparison table and figures.
* `ablation-eval/reader_ablation_kaggle.ipynb`: **Kaggle (T4, about 100 minutes) or local with an NVIDIA GPU.** Full pipeline ablation on 923 unseen questions: HES-RAG + fine-tuned reader (full), hybrid RRF instead of HES-RAG, untrained base model instead of the adapter, and gold paragraphs (oracle). It uses the saved retrieval results of sections 4 and 5. Without a GPU, run cell L-1.1 and then cell 6, which gives the error split from the saved files. Saved results: `ablation-eval/`. A local run writes to `ablation-eval/local_run/`.
* `dev_results/reader_dev_kaggle.ipynb`: **Kaggle (T4, about 3 hours plus retrieval) or local with an NVIDIA GPU.** The final run on all 7,405 HotpotQA dev questions with the frozen configuration (HES-RAG top 5, adapter `5k_mix80`). The dev set is used once, so it is not expected to be re-run (the use is logged in `DEV_USAGE_LOG.txt`). Without a GPU, run cell L-1.1, then cells 4 and 5, which print the scores of the saved results. Submission file: `dev_results/eval/pred_final_dev_hes_top5.json` (official HotpotQA format).
* `tuning/reader_train_kaggle.ipynb`: **Kaggle (T4) or local with an NVIDIA GPU.** Prepares the data, trains one adapter (choose `2k_mix50` ... `5k_mix100` in cell 2.1) and scores it on the held-out questions. Training takes about 45 minutes for 2k questions and about 2 hours for 5k, plus about 30 minutes for the evaluation, so it is not expected to be re-run. The six adapters in `tuning/runs/` were trained this way; a local run writes to `tuning/local_run/`.

**Script**
* `python -m structure.experiments.reader_reproduce 5k_mix80` re-runs one adapter (any of 2k_mix50, 2k_mix80, 2k_mix100, 5k_mix50, 5k_mix80, 5k_mix100) on the held-out questions and writes to `reproduced/`. It needs an NVIDIA GPU (`pip install -r structure/src/reader/requirements-gpu.txt`). **Without a GPU it does not run the model** (generating 1,000 answers takes hours on a CPU) and prints the scores of the saved results in `tuning/runs/<run>/eval/` instead.

**Results**

| Run (923 unseen questions) | EM | F1 | SP EM | SP F1 |
|---|---|---|---|---|
| full (HES-RAG + fine-tuned) | 64.1 | 71.4 | 38.5 | 72.3 |
| no HES (hybrid RRF) | 59.4 | 67.0 | 32.8 | 67.9 |
| no fine-tuning (base model) | 57.4 | 64.7 | 13.8 | 44.6 |
| oracle (gold paragraphs) | 80.3 | 88.2 | 58.6 | 86.8 |

* Dev set (7,405 questions, final run): EM 49.3, F1 61.3, SP EM 35.8, SP F1 69.5. The dev questions are all hard, and the 923 held-out questions are mixed (easy, medium, hard).

**Using the reader on your own retrieved paragraphs**
* The input is one row per question: `id`, `question` and `paragraphs`, a list of `{"title", "sentences"}`. `sentences` must be the HotpotQA sentence list, not one joined string. For scoring, a row can also have `answer`, `gold_sp` and `type`.
* `data.from_retrieved` builds a row, `model.load_reader(config.adapter_repo(...))` loads an adapter (no argument gives the untrained base model), `model.answer` generates the replies, `evaluate.score_row` scores one reply and `evaluate.evaluate` evaluates whole files of rows. All are in `structure/src/reader/`; an NVIDIA GPU is needed to load the adapter.
* Scoring uses `structure/src/reader/hotpot_eval.py` (the answer and supporting-fact functions of the official `hotpot_evaluate_v1.py`). Replies that are not valid JSON score 0, and prompts over 2,048 tokens count as failures.

**Training code**
* `data.prepare`, `train.train` and `evaluate.evaluate` in `structure/src/reader/`. The versions used are in `structure/src/reader/requirements-gpu.txt`. Run names are `reader_<size>_mix<share of both-gold rows>_s<seed>`. Unit tests (CPU): `structure/tests/test_reader.py`.

# Reproducibility Notes

- Random seed: 142
- Held-out evaluation questions: 1,000
- HES training questions: 20,000
- Dense retrieval depth: 100
- BM25 retrieval depth: 100
- RRF constant: 60
- HES reranking pool: 15 paragraphs
- Reader context: Top five paragraphs




# Additional Disclosures


**For Testing : Please use random seed 142 for reproducibility**
**Calling Entry Point Main.py**
* (ie): For a training loop using the pipeline, and a 'RAG' system
```
python3 main.py --training -p "rag"
```

**Before Running the hybrid / rag pipeline(s)**
```
export MISTRAL_API_KEY="[YOUR_KEY_ID_HERE_PLEASE]"
```
*Alternatively on Windows*
```
$env:MISTRAL_API_KEY = "[YOUR_KEY_ID_HERE_PLEASE]"
```
*Ensuring your in your virtual environment for both(!)*

**Entering Virtual Environment**
```
source env/bin/activate
```
alterantively for windows
```
env\Scripts\activate.bat
```

## Prompt evaluation runs

These commands use the report's 1,000-question holdout and saved evidence in
`prompt_sufficiency_evaluation/`. Run them from the repository root after
installing dependencies. For local evaluation, start the Unsloth Windows app's
OpenAI-compatible server, load the model configured as `local` in
`structure/src/llm_client.py` (`unsloth/Qwen3-14B-GGUF:UD-Q4_K_XL`), and set
`LOCAL_API_KEY` to the API key generated by Unsloth when creating that server
configuration. In PowerShell:

```powershell
$env:LOCAL_API_KEY = "<the-key-from-Unsloth>"
```

The local client connects to `http://127.0.0.1:8889/v1`. Only the key for the
selected provider is needed; the other provider keys are not required.

Run all three answer prompt templates (few-shot, zero-shot, and zero-shot CoT)
with the gold supporting paragraphs:

```powershell
python -m structure.src.prompts.pipeline --model local --input-file prompt_sufficiency_evaluation/report_holdout_prompt_top5.jsonl --context-key gold --limit 1000
```

Run HES-RAG evidence with the few-shot prompt template:

```powershell
python -m structure.src.prompts.pipeline --model local --input-file prompt_sufficiency_evaluation/report_holdout_prompt_top5.jsonl --context-key hes --prompt few-shot --limit 1000
```

Run both sufficiency prompt templates (zero-shot and few-shot) on the 2,994
saved sufficiency variants:

```powershell
python -m structure.src.prompts.sufficiency_pipeline --model local --input-file prompt_sufficiency_evaluation/report_holdout_sufficiency_variants.jsonl --prompt-template both --limit 2994
```

Each prompt template writes a JSON result and a JSONL checkpoint under
`structure/outputs/prompt_results/` or
`structure/outputs/sufficiency_results/`. The checkpoint is flushed after
every sample and retains completed results if a run is interrupted; completed
JSON files include the rendered prompt, response, per-sample results, and
run metadata. The sufficiency variants contain 998 all-gold, 998 some-gold,
and 998 no-gold evidence cases.

See [prompt_sufficiency_evaluation/README.md](prompt_sufficiency_evaluation/README.md)
for details on how the saved inputs were built and the context-key options.

### Generating table for gold and hes-rag comparison
```powershell
python structure/src/prompts/prompt_performance_table.py
```

**To Run Evaluations to obtain metrics**
* For the standard RAG pipeline
```
python .\structure\src\evaluation_baselines.py --rag-module .\structure\src\rag_pipeline.py --data heldout --holdout 1000 --out standard_rag_evaluation
```
* For the HES-RAG (modified) pipeline
```
python .\structure\src\hybrid_pipeline.py --rag-module .\structure\src\rag_pipeline.py --data heldout --holdout 1000 --ranker-train 20000 --depth 100 --pool 15 --top 50 --out Hes_RAG_evaluation
```

**Structure / Directory Notes**
* structure/src/supervised_agent : Contains the fine-tuned (supervised) LLM model 


**ABLATION RESULTS**
* Ablation will be handled in Hes_RAG_evaluation/hes_diagram_generator.py
* Within this directory there will be a functioned "generate_ablation_analysis"
* **relevant ablation files** : hes_ablation_results.csv & hes_feature_contributions.csv


**Requirements**
* Pyplot
* Matplotlib
* Spacy
* PyTorch ( 3.0v ) 
