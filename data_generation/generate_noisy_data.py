"""
Gemma 4 Role #1: Synthetic Training Data Generator

Takes clean medical dialogue datasets and generates realistic noisy
ASR transcripts paired with clean structured outputs.

This is the core innovation — Gemma 4 is both the teacher AND the student.

Usage:
    # Generate from SOAP dialogue dataset
    python data_generation/generate_noisy_data.py \
        --model unsloth/gemma-4-E4B-it \
        --dataset soap_dialogues \
        --num_samples 5000 \
        --output data/generated/noisy_training_data.jsonl

    # Generate multilingual (Hinglish) noisy data
    python data_generation/generate_noisy_data.py \
        --model unsloth/gemma-4-E4B-it \
        --dataset soap_dialogues \
        --num_samples 1000 \
        --multilingual \
        --output data/generated/hinglish_training_data.jsonl
"""

import json
import argparse
import random
from pathlib import Path
from tqdm import tqdm
from datasets import load_from_disk, load_dataset

from prompts import (
    NOISE_GENERATION_SYSTEM, NOISE_GENERATION_USER,
    CLEAN_OUTPUT_SYSTEM, CLEAN_OUTPUT_USER,
    TABULAR_TO_CONVERSATION_SYSTEM, TABULAR_TO_CONVERSATION_USER,
    MULTILINGUAL_NOISE_SYSTEM, MULTILINGUAL_NOISE_USER,
)

# ──────────────────────────────────────────────────────────────
# Model Loading
# ──────────────────────────────────────────────────────────────

def load_gemma4(model_name: str = "unsloth/gemma-4-E4B-it"):
    """Load Gemma 4 E4B for data generation."""
    from unsloth import FastModel

    print(f"📦 Loading {model_name} for data generation...")
    model, tokenizer = FastModel.from_pretrained(
        model_name=model_name,
        max_seq_length=8192,
        dtype=None,
        load_in_4bit=True,
    )
    print("✅ Model loaded!")
    return model, tokenizer


def generate_response(model, tokenizer, system_prompt: str, user_prompt: str,
                      max_new_tokens: int = 2048, temperature: float = 0.8) -> str:
    """Generate a response from Gemma 4."""
    messages = [
        {"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}
    ]

    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=True,
        top_p=0.9,
        repetition_penalty=1.1,
    )

    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True)
    return response.strip()


# ──────────────────────────────────────────────────────────────
# Dataset Loaders — Extract clean dialogues from various formats
# ──────────────────────────────────────────────────────────────

def load_soap_dialogues(data_dir: Path, max_samples: int = None):
    """Load omi-health/medical-dialogue-to-soap-summary dataset."""
    path = data_dir / "soap_dialogues"
    if path.exists():
        ds = load_from_disk(str(path))
    else:
        print("  Dataset not on disk, downloading...")
        ds = load_dataset("omi-health/medical-dialogue-to-soap-summary", split="train")

    dialogues = []
    for i, row in enumerate(ds):
        if max_samples and i >= max_samples:
            break
        # Extract dialogue and SOAP note from the dataset
        dialogue = row.get("dialogue", row.get("input", row.get("conversation", "")))
        soap = row.get("soap", row.get("output", row.get("summary", "")))
        if dialogue and soap:
            dialogues.append({"dialogue": dialogue, "soap_note": soap})

    return dialogues


def load_chatdoctor(data_dir: Path, max_samples: int = None):
    """Load ChatDoctor-HealthCareMagic dataset."""
    path = data_dir / "chatdoctor"
    if path.exists():
        ds = load_from_disk(str(path))
    else:
        ds = load_dataset("lavita/ChatDoctor-HealthCareMagic-100k", split="train")

    dialogues = []
    for i, row in enumerate(ds):
        if max_samples and i >= max_samples:
            break
        instruction = row.get("instruction", row.get("input", ""))
        output = row.get("output", row.get("response", ""))
        if instruction and output:
            # Format as a simple dialogue
            dialogue = f"Patient: {instruction}\nDoctor: {output}"
            dialogues.append({"dialogue": dialogue, "soap_note": None})

    return dialogues


def load_generic_dialogue(data_dir: Path, dataset_name: str, max_samples: int = None):
    """Load any dialogue dataset with common column names."""
    path = data_dir / dataset_name
    if path.exists():
        ds = load_from_disk(str(path))
    else:
        return []

    dialogues = []
    for i, row in enumerate(ds):
        if max_samples and i >= max_samples:
            break
        # Try common column names
        for col in ["dialogue", "input", "conversation", "text", "content"]:
            if col in row and row[col]:
                dialogues.append({"dialogue": row[col], "soap_note": None})
                break

    return dialogues


# ──────────────────────────────────────────────────────────────
# Core Data Generation Functions
# ──────────────────────────────────────────────────────────────

def generate_noisy_transcript(model, tokenizer, clean_dialogue: str,
                              multilingual: bool = False) -> str:
    """Step 1: Generate a noisy ASR-like transcript from clean dialogue."""
    if multilingual:
        system = MULTILINGUAL_NOISE_SYSTEM
        user = MULTILINGUAL_NOISE_USER.format(clean_dialogue=clean_dialogue)
    else:
        system = NOISE_GENERATION_SYSTEM
        user = NOISE_GENERATION_USER.format(clean_dialogue=clean_dialogue)

    return generate_response(model, tokenizer, system, user,
                             max_new_tokens=2048, temperature=0.85)


def generate_clean_output(model, tokenizer, noisy_transcript: str,
                          schema: dict) -> str:
    """Step 2: Generate clean structured output from noisy transcript."""
    schema_str = json.dumps(schema, indent=2)
    user = CLEAN_OUTPUT_USER.format(schema=schema_str,
                                    noisy_transcript=noisy_transcript)

    return generate_response(model, tokenizer, CLEAN_OUTPUT_SYSTEM, user,
                             max_new_tokens=2048, temperature=0.3)


def generate_single_training_pair(model, tokenizer, clean_dialogue: str,
                                   schema: dict, multilingual: bool = False) -> dict:
    """Generate one complete training pair: noisy input → clean output."""
    # Step 1: Generate noisy version
    noisy_transcript = generate_noisy_transcript(model, tokenizer,
                                                  clean_dialogue, multilingual)

    # Step 2: Generate clean structured output from the noisy version
    clean_output = generate_clean_output(model, tokenizer,
                                          noisy_transcript, schema)

    # Validate that clean_output is valid JSON
    try:
        parsed_output = json.loads(clean_output)
    except json.JSONDecodeError:
        # Try to extract JSON from the response
        import re
        json_match = re.search(r'\{[\s\S]*\}', clean_output)
        if json_match:
            try:
                parsed_output = json.loads(json_match.group())
                clean_output = json.dumps(parsed_output)
            except json.JSONDecodeError:
                return None  # Skip this sample if JSON is invalid
        else:
            return None

    return {
        "clean_dialogue": clean_dialogue,
        "noisy_transcript": noisy_transcript,
        "structured_output": clean_output,
        "multilingual": multilingual,
    }


# ──────────────────────────────────────────────────────────────
# Main Generation Pipeline
# ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic noisy training data")
    parser.add_argument("--model", type=str, default="unsloth/gemma-4-E4B-it",
                        help="Gemma 4 model to use for generation")
    parser.add_argument("--dataset", type=str, default="soap_dialogues",
                        choices=["soap_dialogues", "chatdoctor", "medical_terms",
                                 "know_medical_v2", "medical_wikidoc", "medical_advice", "all"],
                        help="Source dataset to use")
    parser.add_argument("--num_samples", type=int, default=5000,
                        help="Number of training pairs to generate")
    parser.add_argument("--multilingual", action="store_true",
                        help="Generate Hinglish/code-switched noisy data")
    parser.add_argument("--multilingual_ratio", type=float, default=0.2,
                        help="Fraction of samples to make multilingual (when not --multilingual)")
    parser.add_argument("--schema", type=str, default="soap",
                        choices=["soap", "systems_based", "custom_opd", "mixed"],
                        help="Hospital schema to use for output format")
    parser.add_argument("--output", type=str, default="data/generated/noisy_training_data.jsonl",
                        help="Output file path")
    parser.add_argument("--data_dir", type=str, default="data/raw",
                        help="Directory containing downloaded datasets")
    args = parser.parse_args()

    # Load schema(s)
    schema_dir = Path(__file__).parent.parent / "data" / "schemas"
    schemas = {}
    for schema_file in schema_dir.glob("*.json"):
        with open(schema_file) as f:
            schemas[schema_file.stem] = json.load(f)

    if args.schema == "mixed":
        schema_list = list(schemas.values())
    else:
        schema_name = f"{args.schema}_schema"
        if schema_name not in schemas:
            print(f"❌ Schema {schema_name} not found. Available: {list(schemas.keys())}")
            return
        schema_list = [schemas[schema_name]]

    # Load source dialogues
    data_dir = Path(args.data_dir)
    print(f"\n📂 Loading source dialogues from {data_dir}...")

    all_dialogues = []
    if args.dataset == "all":
        datasets_to_load = ["soap_dialogues", "chatdoctor", "know_medical_v2",
                            "medical_wikidoc", "medical_terms", "medical_advice"]
    else:
        datasets_to_load = [args.dataset]

    for ds_name in datasets_to_load:
        print(f"  Loading {ds_name}...")
        if ds_name == "soap_dialogues":
            dialogues = load_soap_dialogues(data_dir, args.num_samples)
        elif ds_name == "chatdoctor":
            dialogues = load_chatdoctor(data_dir, args.num_samples)
        else:
            dialogues = load_generic_dialogue(data_dir, ds_name, args.num_samples)
        all_dialogues.extend(dialogues)
        print(f"    Loaded {len(dialogues)} dialogues")

    if not all_dialogues:
        print("❌ No dialogues loaded! Run data/download_datasets.py first.")
        return

    # Shuffle and limit
    random.shuffle(all_dialogues)
    all_dialogues = all_dialogues[:args.num_samples]
    print(f"\n📊 Using {len(all_dialogues)} dialogues for generation")

    # Load model
    model, tokenizer = load_gemma4(args.model)

    # Generate training pairs
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    successful = 0
    failed = 0

    print(f"\n🔄 Generating {len(all_dialogues)} noisy training pairs...")
    print(f"   Schema: {args.schema}")
    print(f"   Multilingual: {args.multilingual}")
    print(f"   Output: {output_path}\n")

    with open(output_path, "w", encoding="utf-8") as f:
        for i, dialogue_data in enumerate(tqdm(all_dialogues, desc="Generating")):
            try:
                # Pick schema (random if mixed)
                schema = random.choice(schema_list)

                # Decide if this sample should be multilingual
                is_multilingual = args.multilingual or (
                    random.random() < args.multilingual_ratio
                )

                # Generate training pair
                pair = generate_single_training_pair(
                    model, tokenizer,
                    dialogue_data["dialogue"],
                    schema,
                    multilingual=is_multilingual,
                )

                if pair is not None:
                    # Add metadata
                    pair["schema_name"] = schema.get("schema_name", "unknown")
                    pair["source_soap"] = dialogue_data.get("soap_note", None)

                    f.write(json.dumps(pair, ensure_ascii=False) + "\n")
                    successful += 1
                else:
                    failed += 1

            except Exception as e:
                print(f"  ⚠️ Error on sample {i}: {e}")
                failed += 1

            # Progress update every 100 samples
            if (i + 1) % 100 == 0:
                print(f"  📈 Progress: {successful} successful, {failed} failed")

    print(f"\n✅ Data generation complete!")
    print(f"   Successful: {successful}")
    print(f"   Failed: {failed}")
    print(f"   Output: {output_path}")
    print(f"\n   Next step: python data_generation/format_for_training.py")


if __name__ == "__main__":
    main()
