# Multi-Hop Question Answering

This repository contains a HotPotQA RAG baseline, prompt-template experiments,
and a script for building a sufficiency-labelled HotPotQA dataset.

## Setup

**For Testing : Please use random seed 142 for reproducibility**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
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

The model client reads `MISTRAL_API_KEY`, `OPENRTR_API_KEY`, `GROQ_API_KEY`,
and `LOCAL_API_KEY` when imported. At present, all four variables must be set
even if you select only one model. For example, in PowerShell:

**To Run Evaluations to obtain metrics**
* For the standard RAG pipeline
```
python .\structure\src\evaluation_baselines.py --rag-module .\structure\src\rag_pipeline.py --data heldout --holdout 1000 --out standard_rag_evaluation
```
* For the HES-RAG (modified) pipeline
```
python .\structure\src\hybrid_pipeline.py --rag-module .\structure\src\rag_pipeline.py --data heldout --holdout 1000 --ranker-train 20000 --depth 100 --pool 15 --top 50 --out hes_rag_evaluation
```

**Structure / Directory Notes**
* structure/src/supervised_agent : Contains the fine-tuned (supervised) LLM model 


**ABLATION RESULTS**
* Ablation will be handled in hes_rag_evaluation/hes_diagram_generator.py
* Within this directory there will be a functioned "generate_ablation_analysis"
* **relevant ablation files** : hes_ablation_results.csv & hes_feature_contributions.csv


**Requirements**
* Pyplot
* Matplotlib
* Spacy
* PyTorch ( 3.0v ) 
