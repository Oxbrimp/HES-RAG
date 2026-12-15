import pandas as pd
from . import config
from .data import load_jsonl
from .model import load_base_for_training


# trains the reader (LoRA on the 4-bit base model) on prepared_dir/train.jsonl, returns the adapter folder
#   settings follow the Unsloth notebooks (params in in config.py)
#   the loss only on assistant reply - train_on_responses_only
#   prepared_dir: folder written by data.py
#   max_steps < -1 trains one full epoch
def train(prepared_dir, run_name, out_root="/kaggle/working", max_steps=-1):
    model, tokenizer = load_base_for_training()

    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import is_bfloat16_supported
    from unsloth.chat_templates import train_on_responses_only

    output_dir = f"{out_root}/outputs/{run_name}"
    adapter_dir = f"{out_root}/adapters/{run_name}"

    rows = load_jsonl(f"{prepared_dir}/train.jsonl")
    train_dataset = Dataset.from_list([{"text": r["text"]} for r in rows])

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=config.MAX_SEQ_LEN,   # Unsloth packs short rows by default (see its log)
            per_device_train_batch_size=config.BATCH_SIZE,
            gradient_accumulation_steps=config.GRAD_ACCUM,   # with packing Unsloth changes 2 x 8 to 2 x 4 (about 15 documents per step)
            warmup_steps=config.WARMUP_STEPS,
            num_train_epochs=1,
            max_steps=max_steps,
            learning_rate=config.LEARNING_RATE,
            lr_scheduler_type="linear",
            optim="adamw_8bit",
            weight_decay=0.01,
            bf16=is_bfloat16_supported(),
            fp16=not is_bfloat16_supported(), # no bfloat16 on T4
            logging_steps=5,
            save_steps=25,
            save_total_limit=2,
            output_dir=output_dir,
            report_to="none",
            seed=config.SEED))

    # loss only on assitant's reply 
    trainer = train_on_responses_only(trainer, instruction_part=config.USER_START,
                                      response_part=config.ASSISTANT_START)

    stats = trainer.train()

    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    pd.DataFrame(trainer.state.log_history).to_csv(f"{output_dir}/log_history.csv", index=False)
    print(f"saved {adapter_dir} | {stats.metrics['train_runtime'] / 60:.1f} min | final loss {stats.training_loss:.4f}")
    return adapter_dir
