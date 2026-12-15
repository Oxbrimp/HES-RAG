"""Run the local prompt and sufficiency evaluations in sequence."""

import argparse
import os
import socket
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROMPT_INPUT = "prompt_sufficiency_evaluation/report_holdout_prompt_top5.jsonl"
SUFFICIENCY_INPUT = "prompt_sufficiency_evaluation/report_holdout_sufficiency_variants.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke-test", action="store_true",
        help="Run 1 prompt question and 3 sufficiency variants per template.",
    )
    args = parser.parse_args()

    python = ROOT / ".venv" / "Scripts" / "python.exe"
    if not python.is_file():
        raise SystemExit(f"Project Python not found: {python}. Create .venv first.")

    try:
        with socket.create_connection(("127.0.0.1", 8889), timeout=2):
            pass
    except OSError as error:
        raise SystemExit(
            "Could not connect to the local model server at 127.0.0.1:8889. "
            "Start the configured Qwen server, then rerun this script. "
            f"Details: {error}"
        ) from error

    os.environ.setdefault("LOCAL_API_KEY", "local")
    for name in ("MISTRAL_API_KEY", "OPENRTR_API_KEY", "GROQ_API_KEY"):
        os.environ.setdefault(name, "unused")

    prompt_limit = "1" if args.smoke_test else "1000"
    sufficiency_limit = "3" if args.smoke_test else "2994"
    runs = [
        (
            "Gold paragraphs with few-shot, zero-shot, and zero-shot CoT",
            ["-m", "structure.src.prompts.pipeline", "--model", "local",
             "--input-file", PROMPT_INPUT, "--context-key", "gold",
             "--limit", prompt_limit],
        ),
        (
            "HES-RAG paragraphs with few-shot",
            ["-m", "structure.src.prompts.pipeline", "--model", "local",
             "--input-file", PROMPT_INPUT, "--context-key", "hes",
             "--prompt", "few-shot", "--limit", prompt_limit],
        ),
        (
            "Sufficiency zero-shot and few-shot on the 2,994 holdout variants",
            ["-m", "structure.src.prompts.sufficiency_pipeline", "--model", "local",
             "--input-file", SUFFICIENCY_INPUT, "--prompt-template", "both",
             "--limit", sufficiency_limit],
        ),
    ]

    for name, command_args in runs:
        print(f"\n=== {name} ===", flush=True)
        result = subprocess.run([str(python), *command_args], cwd=ROOT, check=False)
        if result.returncode:
            raise SystemExit(f"Run failed with exit code {result.returncode}: {name}")

    mode = "Smoke test" if args.smoke_test else "All evaluations"
    print(f"\n{mode} completed. Results are under structure/outputs/.")


if __name__ == "__main__":
    main()
