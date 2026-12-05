"""setting for data prep, training and eval """

BASE_MODEL = "unsloth/Qwen3-4B-Instruct-2507"

# fine-tuned adapter: unzip reader_2k_mix80_s55.zip into structure/data/models/ (path from the repo root)
ADAPTER_PATH = "structure/data/models/reader_2k_mix80_s55"
USER_START = "<|im_start|>user\n"
ASSISTANT_START = "<|im_start|>assistant\n"


SEED = 55
MAX_SEQ_LEN = 2048 # longest prompt
N_PARAGRAPHS = 5 # per prompt
MAX_ANSWER_WORDS = 10
N_TRAIN = 2000
N_HELDOUT = 1000
MAX_NEW_TOKENS = 160

# rows with 2/1/0 gold paragraph
SHARES = (0.8, 0.15, 0.05) 

# LoRA (from the Unsloth notebooks)
LORA_R = 16
LORA_ALPHA = 16
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# training 
BATCH_SIZE = 2
GRAD_ACCUM = 8
LEARNING_RATE = 2e-4
WARMUP_STEPS = 10