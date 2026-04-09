"""
Fine-tuning AniSage on Qwen3-0.6B using Unsloth + LoRA.

Dataset: anime_finetune_dataset.jsonl (chat format: system/user/assistant)
Model:   unsloth/Qwen3-0.6B  (closest to "qwen3 0.8b" — Qwen3's smallest model is 0.6B)
Output:  outputs/anisage-qwen3-0.6b-lora/
"""

import os
import json
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template

# ── Config ────────────────────────────────────────────────────────────────────

MODEL_NAME    = "unsloth/Qwen3-0.6B"
DATASET_PATH  = "anime_finetune_dataset.jsonl"
OUTPUT_DIR    = "outputs/anisage-qwen3-0.6b-lora"
MAX_SEQ_LEN   = 2048
LOAD_IN_4BIT  = True

# LoRA hyperparameters
LORA_RANK        = 16
LORA_ALPHA       = 32
LORA_DROPOUT     = 0
TARGET_MODULES   = ["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"]

# Training hyperparameters
BATCH_SIZE          = 2
GRAD_ACCUM_STEPS    = 4
NUM_TRAIN_EPOCHS    = 3
LEARNING_RATE       = 2e-4
WARMUP_RATIO        = 0.05
LR_SCHEDULER        = "cosine"
WEIGHT_DECAY        = 0.01
MAX_GRAD_NORM       = 1.0
LOGGING_STEPS       = 10
SAVE_STEPS          = 100
FP16                = False   # set True if your GPU supports it
BF16                = True    # Ampere+ GPUs; set False otherwise


# ── Load model & tokenizer ────────────────────────────────────────────────────

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LEN,
    load_in_4bit=LOAD_IN_4BIT,
    dtype=None,  # auto-detect
)

tokenizer = get_chat_template(tokenizer, chat_template="qwen-3")

# ── Add LoRA adapters ─────────────────────────────────────────────────────────

model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_RANK,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    target_modules=TARGET_MODULES,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
    use_rslora=False,
)

model.print_trainable_parameters()

# ── Load & format dataset ─────────────────────────────────────────────────────

def load_jsonl(path: str) -> Dataset:
    with open(path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    return Dataset.from_list(records)


def format_chat(batch):
    """Apply the model's chat template to each conversation."""
    texts = []
    for messages in batch["messages"]:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        texts.append(text)
    return {"text": texts}


dataset = load_jsonl(DATASET_PATH)
dataset = dataset.map(format_chat, batched=True)
print(f"Dataset loaded: {len(dataset)} examples")
print("\nSample formatted text:\n", dataset[0]["text"][:500], "...\n")

# ── Trainer ───────────────────────────────────────────────────────────────────

training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_TRAIN_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM_STEPS,
    learning_rate=LEARNING_RATE,
    warmup_ratio=WARMUP_RATIO,
    lr_scheduler_type=LR_SCHEDULER,
    weight_decay=WEIGHT_DECAY,
    max_grad_norm=MAX_GRAD_NORM,
    fp16=FP16,
    bf16=BF16,
    logging_steps=LOGGING_STEPS,
    save_steps=SAVE_STEPS,
    save_total_limit=2,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LEN,
    packing=True,          # pack short sequences together for efficiency
    report_to="none",      # change to "wandb" if you want W&B logging
    seed=42,
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=training_args,
)

# ── Train ─────────────────────────────────────────────────────────────────────

print("Starting training...")
trainer_stats = trainer.train()
print(f"\nTraining complete. Stats: {trainer_stats}")

# ── Save ──────────────────────────────────────────────────────────────────────

lora_path = os.path.join(OUTPUT_DIR, "lora_adapter")
model.save_pretrained(lora_path)
tokenizer.save_pretrained(lora_path)
print(f"LoRA adapter saved to: {lora_path}")

# Save merged 16-bit model (optional, comment out to save disk space)
merged_path = os.path.join(OUTPUT_DIR, "merged_16bit")
model.save_pretrained_merged(merged_path, tokenizer, save_method="merged_16bit")
print(f"Merged 16-bit model saved to: {merged_path}")

# Save as GGUF for Ollama / llama.cpp (optional)
gguf_path = os.path.join(OUTPUT_DIR, "gguf_q4_k_m")
model.save_pretrained_gguf(gguf_path, tokenizer, quantization_method="q4_k_m")
print(f"GGUF model saved to: {gguf_path}")
