# Multi-Hop Question Answering

This repository contains a HotPotQA RAG baseline, prompt-template experiments,
and a script for building a sufficiency-labelled HotPotQA dataset.

## Setup

From the repository root, create and activate a virtual environment, then
install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The model client reads `MISTRAL_API_KEY`, `OPENRTR_API_KEY`, `GROQ_API_KEY`,
and `LOCAL_API_KEY` when imported. At present, all four variables must be set
even if you select only one model. For example, in PowerShell:

```powershell
$env:GROQ_API_KEY = "your-key"
$env:MISTRAL_API_KEY = "your-key"
$env:OPENRTR_API_KEY = "your-key"
$env:LOCAL_API_KEY = "your-key"
```

Keep API keys out of source control.

## Run prompt experiments

Prompt code and text templates are grouped under `structure/src/prompts/`.
From the repository root, run all prompt templates against HotPotQA:

```bash
python -m structure.src.prompts.pipeline --model groq --dataset validation --limit 10
```

`--model` accepts `mistral`, `openrouter`, `groq`, or `local`.
`--dataset` accepts `train` or `validation`. Results are written to
`structure/outputs/prompt_results/`.

## Build the sufficiency dataset

Download HotPotQA and generate the derived dataset locally:

```bash
python -m structure.src.build_sufficiency_dataset
```

The output is written to `structure/data/hotpotqa_sufficiency/` as Parquet
train and validation splits.

## Run sufficiency classification

This streams examples from the public `JAMM032/hotpotqa-sufficiency` dataset
and asks the model whether the selected evidence is sufficient:

```bash
python -m structure.src.prompts.sufficiency_pipeline --model groq --dataset validation --limit 10
```

For insufficient examples, the model's follow-up query is saved in the results
under `retrieval_query`; this command does not initialize or call RAG. Results
are written to `structure/outputs/sufficiency_results/`.

## Run the RAG example

Build the retrieval corpus and index, then run the sample query:

```bash
python -m structure.src.rag_pipeline
```

This requires the RAG dependencies and `MISTRAL_API_KEY`. The current
`Main.py` training/testing entry point is still a work in progress; use the
module commands above for the implemented scripts.
