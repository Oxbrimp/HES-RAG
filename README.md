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
``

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

## Report evaluation runs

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
