"""
Convert generated noisy training data into Unsloth SFT chat format.

Usage:
    python data_generation/format_for_training.py \
        --input data/generated/noisy_training_data.jsonl \
        --output data/generated/training_ready.jsonl
"""

import json
import argparse
from pathlib import Path
from data_generation.prompts import CLEAN_OUTPUT_SYSTEM


def format_single_example(pair: dict) -> dict:
    """Convert a single noisy→clean pair into Unsloth chat format."""

    # Build the system prompt with the schema
    system_prompt = (
        "You are MedScribe AI. You receive noisy ASR transcripts of doctor-patient "
        "consultations. These transcripts contain filler words, mispronounced medical "
        "terms, and missing details. Your job: extract all clinical information, correct "
        "medical terminology, and output structured clinical notes as JSON. "
        "Flag any items where confidence is below 0.95 in the flagged_items array. "
        f"Output schema: {pair.get('schema_name', 'SOAP Note')} format."
    )

    # The user message is the noisy transcript
    user_message = pair["noisy_transcript"]

    # The assistant message is the clean structured output
    assistant_message = pair["structured_output"]

    return {
        "conversations": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": assistant_message},
        ]
    }


def main():
    parser = argparse.ArgumentParser(description="Format data for Unsloth SFT")
    parser.add_argument("--input", type=str, required=True, help="Input JSONL from generate_noisy_data.py")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL for training")
    parser.add_argument("--val_split", type=float, default=0.05, help="Validation split ratio")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"📂 Reading from {input_path}...")

    examples = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                pair = json.loads(line)
                formatted = format_single_example(pair)
                if formatted:
                    examples.append(formatted)
            except (json.JSONDecodeError, KeyError) as e:
                continue

    print(f"✅ Formatted {len(examples)} training examples")

    # Split into train and val
    import random
    random.shuffle(examples)
    val_size = int(len(examples) * args.val_split)
    val_examples = examples[:val_size]
    train_examples = examples[val_size:]

    # Write train
    train_path = output_path
    with open(train_path, "w", encoding="utf-8") as f:
        for ex in train_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    # Write val
    val_path = output_path.with_suffix(".val.jsonl")
    with open(val_path, "w", encoding="utf-8") as f:
        for ex in val_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"📊 Train: {len(train_examples)} examples → {train_path}")
    print(f"📊 Val:   {len(val_examples)} examples → {val_path}")
    print(f"\nNext step: python training/finetune_gemma4.py")


if __name__ == "__main__":
    main()
