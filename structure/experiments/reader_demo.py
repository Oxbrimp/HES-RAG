# Runs the fine-tuned reader on one HotpotQA-style question
# downloads the adapter in config.DEFAULT_ADAPTER from Hugging Face on first run
# run from the repo root: python -m structure.experiments.reader_demo
#   add --base to use the untrained base model instead
import json
import sys

from structure.src.reader import config, model

row = {
    "id": "demo-1",
    "question": "Were Scott Derrickson and Ed Wood of the same nationality?",
    "paragraphs": [
        {"title": "Scott Derrickson",
         "sentences": ["Scott Derrickson (born July 16, 1966) is an American director, screenwriter and producer.",
                       "He lives in Los Angeles, California."]},
        {"title": "Ed Wood",
         "sentences": ["Edward Davis Wood Jr. (October 10, 1924 – December 10, 1978) was an American filmmaker, actor, writer, producer, and director."]},
    ],
}

adapter_path = None if "--base" in sys.argv else config.adapter_repo(config.DEFAULT_ADAPTER)
reader, tokenizer = model.load_reader(adapter_path)

result = next(model.answer(reader, tokenizer, [row]))
print("prompt tokens:", result["prompt_tokens"])
print("raw reply:", result["reply"])
print("answer:", json.loads(result["reply"])["answer"])
    