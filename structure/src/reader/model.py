# Functions for loading reader model and generating answers
# NVIDIA GPU: loaded in 4-bit with Unsloth (same as training)
# CPU only: fallback to transformers, peft bfloat16. requires 8gb memory, very slow
#   only suitable for testing few questions
#
# unsloth, transformers and peft are imported inside the functions: unsloth only works with
# an NVIDIA GPU, and it has to be imported before transformers/peft to patch them
import torch

from . import config
from .prompts import render_prompt


def _device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# 4-bit base model with a new LoRA adapter, ready for training
# returns (model, tokenizer)
def load_base_for_training(base_model=config.BASE_MODEL,
                           max_seq_len=config.MAX_SEQ_LEN, seed=config.SEED):
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=max_seq_len,
        load_in_4bit=True)

    model = FastLanguageModel.get_peft_model(
        model,
        r=config.LORA_R, lora_alpha=config.LORA_ALPHA, lora_dropout=0, bias="none",
        target_modules=config.LORA_TARGETS,
        use_gradient_checkpointing="unsloth",
        random_state=seed)

    return model, tokenizer


# loads model for answering, returns (model, tokenizer)
# gets a Hugging Face repo id or a local adapter folder (config.adapter_repo(name) / config.adapter_path(name))
#   by default loads the untrained base model
def load_reader(adapter_path=None, max_seq_len=config.MAX_SEQ_LEN):
    if _device() != "cuda":
        return _load_reader_without_gpu(adapter_path)

    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=adapter_path or config.BASE_MODEL,
        max_seq_length=max_seq_len,
        load_in_4bit=True)

    FastLanguageModel.for_inference(model)
    return model, tokenizer


# when no cuda loads bfloat16 base model,
# with the LoRA adapter if one is given
def _load_reader_without_gpu(adapter_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(config.BASE_MODEL, dtype=torch.bfloat16).to(_device())
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
    tokenizer = AutoTokenizer.from_pretrained(adapter_path or config.BASE_MODEL)
    model.eval()
    return model, tokenizer


# number of tokens in a prompt
def count_tokens(tokenizer, prompt):
    return len(tokenizer(text=prompt, add_special_tokens=False)["input_ids"])


# takes one prompt string (chat template already applied) for the model to continue
# returns only the newly generated text (greedy, so the same prompt gives the same reply)
def generate(model, tokenizer, prompt, max_new_tokens=config.MAX_NEW_TOKENS):
    inputs = tokenizer(text=prompt, return_tensors="pt", add_special_tokens=False).to(model.device)

    with torch.no_grad():
        output_tokens = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    prompt_length = inputs["input_ids"].shape[1]
    new_tokens = output_tokens[0][prompt_length:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


# answers reader rows one by one, yields {"id", "prompt_tokens", "reply"} per row
# reply is the model's raw text, normally one JSON object: {"answer": ..., "supporting_facts": [[p, s], ...]}
# builds the prompt if the row has none
# prompts over max_seq_len are not generated, the reply is "PROMPT_TOO_LONG"
def answer(model, tokenizer, rows, max_seq_len=config.MAX_SEQ_LEN, max_new_tokens=config.MAX_NEW_TOKENS):
    for row in rows:
        prompt = row.get("prompt") or render_prompt(row, tokenizer)
        prompt_length = count_tokens(tokenizer, prompt)

        if prompt_length > max_seq_len:
            reply = "PROMPT_TOO_LONG"
        else:
            reply = generate(model, tokenizer, prompt, max_new_tokens)

        yield {"id": row["id"], "prompt_tokens": prompt_length, "reply": reply}
