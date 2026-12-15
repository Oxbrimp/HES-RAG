"""setting for data prep, training and eval """

BASE_MODEL = "unsloth/Qwen3-4B-Instruct-2507"

# fine-tuned adapters
HF_USER = "e-p-i-t-o-m-e"
ADAPTERS_DIR = "structure/data/models"  # local folder for downloaded adapters
ADAPTER_NAMES = ["2k_mix50", "2k_mix80", "2k_mix100", "5k_mix50", "5k_mix80", "5k_mix100"]
DEFAULT_ADAPTER = "5k_mix80"

# returns hugging face repo id 
#   5k_mix80' -> 'e-p-i-t-o-m-e/reader-5k-mix80-s55
def adapter_repo(name):
    return f"{HF_USER}/reader-{name.replace('_', '-')}-s55"

# returns local adapter folder path
#   '5k_mix80' -> 'structure/data/models/reader_5k_mix80_s55'
def adapter_path(name):
    return f"{ADAPTERS_DIR}/reader_{name}_s55"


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
GRAD_ACCUM = 8   # value passed to the trainer; Unsloth packing turns 2 x 8 into 2 x 4 (see the training logs)
LEARNING_RATE = 2e-4
WARMUP_STEPS = 10