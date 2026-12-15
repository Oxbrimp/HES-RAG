# Report evaluation inputs

The two JSONL files here contain evaluation inputs built from the same 1,000 HotPotQA training holdout questions (seed 142) used in the report's retrieval comparison.

## Prompt + RAG

Run all three prompt templates (few-shot, zero-shot, and zero-shot CoT) on the report's 1,000 questions. For the Hybrid RRF retrieved top five:

```powershell
python -m structure.src.prompts.pipeline --model groq --input-file prompt_sufficiency_evaluation/report_holdout_prompt_top5.jsonl --context-key hybrid_rrf --limit 1000
```

Use `--context-key hes --prompt few-shot` to run only the selected few-shot prompt with HES-RAG's top five. Use `--context-key gold` for the full original paragraphs for the gold supporting titles (an oracle-evidence condition). Each row contains `id`, `question`, `answer`, `retrieved_contexts`, and `reference`. The `answer` and `reference` fields are for scoring only; do not include them in model prompts. Three few-shot demonstrations from training rows outside the 1,000 held-out IDs are bundled in the first JSONL row, so this evaluation input does not need to fetch HotPotQA at run time.

## Sufficiency + RAG

Run sufficiency classification on variants derived from the same source questions:

```powershell
python -m structure.src.prompts.sufficiency_pipeline --model groq --input-file prompt_sufficiency_evaluation/report_holdout_sufficiency_variants.jsonl --prompt-template both --limit 2994
```

The variants comprise 998 all-gold, 998 some-gold, and 998 no-gold evidence cases. Two source questions with more than five gold supporting-fact pairs are skipped by the existing builder. `--prompt-template both` runs the zero-shot and few-shot templates on the same variants; the local JSONL includes three few-shot examples (one sufficient and two insufficient) from distinct questions in the separate ranker-training pool, outside the 1,000 evaluation questions. With local input and no template option, the runner defaults to zero-shot. `answer` is the sufficiency label; `original_answer` is the HotPotQA answer.

For each prompt template, the prompt runner saves a uniquely named JSON result and an append-only JSONL checkpoint under `structure/outputs/prompt_results/`. The JSON includes the exact template and rendered prompt per sample, few-shot example IDs and contents, raw model reply, parsed prediction, gold answer, per-sample and aggregate EM/F1, response token usage and finish metadata when the provider returns it, request model/endpoint and defaulted generation parameters, latency, and run timestamps. The JSONL checkpoint flushes after every completed sample; if a run is interrupted, completed responses remain there and no final JSON is written for that unfinished template.

The sufficiency runner also writes a JSONL checkpoint after each response, so completed cases remain recorded if a later request fails. Invalid decision formatting is recorded as an incorrect `invalid` prediction and does not abort the full run. The provider currently receives no explicit temperature, token limit, or top-p, so provider defaults are recorded rather than silently assumed. The runner needs the selected model's API key; current model configuration also reads all four provider keys at import time.
