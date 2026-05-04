"""Training hyperparameters for Gemma 4 E4B fine-tuning."""

# Model
MODEL_NAME = "unsloth/gemma-4-E4B-it"
MAX_SEQ_LENGTH = 8192
LOAD_IN_4BIT = True

# LoRA
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# Training
NUM_EPOCHS = 3
LEARNING_RATE = 2e-4
BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 4
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
OPTIMIZER = "adamw_8bit"
LR_SCHEDULER = "cosine"
LOGGING_STEPS = 10
SAVE_STEPS = 100

# Paths
TRAIN_DATA_PATH = "data/generated/training_ready.jsonl"
VAL_DATA_PATH = "data/generated/training_ready.val.jsonl"
OUTPUT_DIR = "training/outputs"
ADAPTER_DIR = "training/outputs/final_adapter"
