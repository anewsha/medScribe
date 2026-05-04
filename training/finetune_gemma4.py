"""
Fine-tune Gemma 4 E4B using Unsloth QLoRA.
Run on AMD MI300X (or any GPU with sufficient VRAM).

Usage:
    python training/finetune_gemma4.py
    python training/finetune_gemma4.py --epochs 5 --lr 1e-4
"""

import json
import argparse
from pathlib import Path
from datasets import Dataset

# ──────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────

def get_args():
    parser = argparse.ArgumentParser(description="Fine-tune Gemma 4 E4B")
    parser.add_argument("--model", type=str, default="unsloth/gemma-4-E4B-it")
    parser.add_argument("--train_data", type=str, default="data/generated/training_ready.jsonl")
    parser.add_argument("--val_data", type=str, default="data/generated/training_ready.val.jsonl")
    parser.add_argument("--output_dir", type=str, default="training/outputs")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--max_seq_length", type=int, default=8192)
    parser.add_argument("--push_to_hub", action="store_true")
    parser.add_argument("--hub_model_id", type=str, default=None)
    return parser.parse_args()


# ──────────────────────────────────────────────────────────────
# Data Loading
# ──────────────────────────────────────────────────────────────

def load_training_data(path: str) -> Dataset:
    """Load JSONL training data into a HuggingFace Dataset."""
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))

    # The Unsloth SFT trainer expects a "conversations" column
    return Dataset.from_list(examples)


def formatting_func(example):
    """Format conversations for the SFT trainer."""
    convos = example.get("conversations", [])
    return {"conversations": convos}


# ──────────────────────────────────────────────────────────────
# Main Training Loop
# ──────────────────────────────────────────────────────────────

def main():
    args = get_args()

    # ── Step 1: Load Model ──
    print("=" * 60)
    print("  MedScribe AI — Gemma 4 E4B Fine-Tuning")
    print("=" * 60)

    from unsloth import FastModel

    print(f"\n📦 Loading model: {args.model}")
    model, tokenizer = FastModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    # ── Step 2: Add LoRA Adapters ──
    print(f"\n🔧 Adding LoRA adapters (r={args.lora_r}, alpha={args.lora_alpha})")
    model = FastModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        max_seq_length=args.max_seq_length,
    )

    # Print trainable params
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"   Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    # ── Step 3: Load Data ──
    print(f"\n📂 Loading training data: {args.train_data}")
    train_dataset = load_training_data(args.train_data)
    print(f"   Train examples: {len(train_dataset)}")

    val_dataset = None
    if Path(args.val_data).exists():
        val_dataset = load_training_data(args.val_data)
        print(f"   Val examples: {len(val_dataset)}")

    # ── Step 4: Configure Trainer ──
    from trl import SFTTrainer
    from transformers import TrainingArguments

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        logging_steps=10,
        save_steps=100,
        save_total_limit=3,
        fp16=False,
        bf16=True,
        report_to="none",
        seed=42,
        eval_strategy="steps" if val_dataset else "no",
        eval_steps=100 if val_dataset else None,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        args=training_args,
        max_seq_length=args.max_seq_length,
    )

    # ── Step 5: Train! ──
    print(f"\n🚀 Starting training...")
    print(f"   Epochs: {args.epochs}")
    print(f"   Effective batch size: {args.batch_size * args.grad_accum}")
    print(f"   Learning rate: {args.lr}")
    print(f"   Output: {output_dir}\n")

    trainer.train()

    # ── Step 6: Save ──
    adapter_dir = output_dir / "final_adapter"
    print(f"\n💾 Saving LoRA adapter to {adapter_dir}")
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # Also save merged model for easier inference
    merged_dir = output_dir / "merged_model"
    print(f"💾 Saving merged model to {merged_dir}")
    model.save_pretrained_merged(str(merged_dir), tokenizer)

    # Push to Hub if requested
    if args.push_to_hub and args.hub_model_id:
        print(f"\n☁️  Pushing to HuggingFace Hub: {args.hub_model_id}")
        model.push_to_hub(args.hub_model_id)
        tokenizer.push_to_hub(args.hub_model_id)

    print("\n✅ Training complete!")
    print(f"   Adapter: {adapter_dir}")
    print(f"   Merged:  {merged_dir}")


if __name__ == "__main__":
    main()
