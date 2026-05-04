"""
Benchmark evaluation — run MedQA, PubMedQA, MedMCQA before and after fine-tuning.

Usage:
    # Baseline (before fine-tuning)
    python training/evaluate_benchmarks.py --model unsloth/gemma-4-E4B-it --output results/baseline.json

    # After fine-tuning
    python training/evaluate_benchmarks.py --model training/outputs/final_adapter --output results/finetuned.json

    # Compare
    python training/evaluate_benchmarks.py --compare results/baseline.json results/finetuned.json
"""

import json
import argparse
import random
from pathlib import Path
from tqdm import tqdm
from datasets import load_dataset, load_from_disk


def load_model(model_path: str):
    """Load Gemma 4 for evaluation."""
    from unsloth import FastModel
    model, tokenizer = FastModel.from_pretrained(
        model_name=model_path,
        max_seq_length=4096,
        dtype=None,
        load_in_4bit=True,
    )
    FastModel.for_inference(model)
    return model, tokenizer


def generate(model, tokenizer, prompt: str, max_tokens: int = 64) -> str:
    """Generate a short response."""
    messages = [{"role": "user", "content": prompt}]
    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=max_tokens, temperature=0.0, do_sample=False)
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# ──────────────────────────────────────────────────────────────
# Benchmark Functions
# ──────────────────────────────────────────────────────────────

def eval_medqa(model, tokenizer, num_samples: int = 200) -> dict:
    """Evaluate on MedQA (USMLE-style questions)."""
    print("\n📊 Evaluating MedQA (USMLE)...")
    try:
        ds = load_dataset("bigbio/med_qa", "med_qa_en_4options_source", split="test")
    except:
        path = Path("data/raw/medqa")
        if path.exists():
            ds = load_from_disk(str(path))
        else:
            return {"error": "MedQA dataset not found. Run download_datasets.py first."}

    ds = ds.shuffle(seed=42).select(range(min(num_samples, len(ds))))
    correct = 0

    for row in tqdm(ds, desc="MedQA"):
        question = row.get("question", "")
        options = row.get("options", row.get("answer_options", []))
        answer = row.get("answer", row.get("correct_answer", ""))

        if isinstance(options, list):
            options_text = "\n".join([f"{chr(65+i)}. {opt}" for i, opt in enumerate(options)])
        elif isinstance(options, dict):
            options_text = "\n".join([f"{k}. {v}" for k, v in options.items()])
        else:
            continue

        prompt = f"Answer this medical question with just the letter (A, B, C, or D).\n\nQuestion: {question}\n\n{options_text}\n\nAnswer:"
        response = generate(model, tokenizer, prompt, max_tokens=8)

        # Extract letter from response
        pred_letter = None
        for char in response.upper():
            if char in "ABCD":
                pred_letter = char
                break

        if pred_letter and pred_letter.lower() in str(answer).lower():
            correct += 1

    accuracy = correct / len(ds) if len(ds) > 0 else 0
    return {"accuracy": accuracy, "correct": correct, "total": len(ds)}


def eval_pubmedqa(model, tokenizer, num_samples: int = 200) -> dict:
    """Evaluate on PubMedQA (yes/no/maybe)."""
    print("\n📊 Evaluating PubMedQA...")
    try:
        ds = load_dataset("bigbio/pubmed_qa", "pubmed_qa_labeled_fold0_source", split="test")
    except:
        path = Path("data/raw/pubmedqa")
        if path.exists():
            ds = load_from_disk(str(path))
        else:
            return {"error": "PubMedQA dataset not found."}

    ds = ds.shuffle(seed=42).select(range(min(num_samples, len(ds))))
    correct = 0

    for row in tqdm(ds, desc="PubMedQA"):
        question = row.get("question", "")
        context = row.get("context", row.get("abstract", ""))
        if isinstance(context, list):
            context = " ".join(context)
        answer = str(row.get("answer", row.get("final_decision", ""))).lower()

        prompt = f"Based on this abstract, answer the question with 'yes', 'no', or 'maybe'.\n\nAbstract: {context[:1000]}\n\nQuestion: {question}\n\nAnswer (yes/no/maybe):"
        response = generate(model, tokenizer, prompt, max_tokens=8).lower()

        for word in ["yes", "no", "maybe"]:
            if word in response and word in answer:
                correct += 1
                break

    accuracy = correct / len(ds) if len(ds) > 0 else 0
    return {"accuracy": accuracy, "correct": correct, "total": len(ds)}


def eval_medmcqa(model, tokenizer, num_samples: int = 200) -> dict:
    """Evaluate on MedMCQA (Indian medical entrance exams)."""
    print("\n📊 Evaluating MedMCQA (AIIMS/NEET)...")
    try:
        ds = load_dataset("medmcqa/medmcqa", split="validation")
    except:
        path = Path("data/raw/medmcqa")
        if path.exists():
            ds = load_from_disk(str(path))
        else:
            return {"error": "MedMCQA dataset not found."}

    ds = ds.shuffle(seed=42).select(range(min(num_samples, len(ds))))
    correct = 0

    for row in tqdm(ds, desc="MedMCQA"):
        question = row.get("question", "")
        opa = row.get("opa", "")
        opb = row.get("opb", "")
        opc = row.get("opc", "")
        opd = row.get("opd", "")
        correct_option = row.get("cop", 0)  # 0-indexed

        prompt = f"Answer this medical question with just the letter (A, B, C, or D).\n\nQuestion: {question}\nA. {opa}\nB. {opb}\nC. {opc}\nD. {opd}\n\nAnswer:"
        response = generate(model, tokenizer, prompt, max_tokens=8)

        pred_letter = None
        for char in response.upper():
            if char in "ABCD":
                pred_letter = char
                break

        answer_map = {0: "A", 1: "B", 2: "C", 3: "D"}
        if pred_letter == answer_map.get(correct_option):
            correct += 1

    accuracy = correct / len(ds) if len(ds) > 0 else 0
    return {"accuracy": accuracy, "correct": correct, "total": len(ds)}


def eval_noisy_cleanup(model, tokenizer, num_samples: int = 50) -> dict:
    """Evaluate model's ability to clean up noisy transcripts."""
    print("\n📊 Evaluating Noisy→Clean accuracy...")
    val_path = Path("data/generated/training_ready.val.jsonl")
    if not val_path.exists():
        return {"error": "Validation data not found. Run data generation first."}

    examples = []
    with open(val_path) as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))

    random.shuffle(examples)
    examples = examples[:num_samples]

    valid_json = 0
    for ex in tqdm(examples, desc="Noisy→Clean"):
        convos = ex["conversations"]
        system = convos[0]["content"]
        user_msg = convos[1]["content"]

        prompt = f"{system}\n\n{user_msg}"
        response = generate(model, tokenizer, prompt, max_tokens=1024)

        try:
            json.loads(response)
            valid_json += 1
        except json.JSONDecodeError:
            import re
            if re.search(r'\{[\s\S]*\}', response):
                try:
                    json.loads(re.search(r'\{[\s\S]*\}', response).group())
                    valid_json += 1
                except:
                    pass

    return {
        "json_validity_rate": valid_json / len(examples) if examples else 0,
        "valid": valid_json,
        "total": len(examples),
    }


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run medical benchmarks")
    parser.add_argument("--model", type=str, default="unsloth/gemma-4-E4B-it")
    parser.add_argument("--output", type=str, default="results/benchmark.json")
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--compare", nargs=2, type=str, default=None,
                        help="Compare two result files: --compare baseline.json finetuned.json")
    args = parser.parse_args()

    if args.compare:
        compare_results(args.compare[0], args.compare[1])
        return

    model, tokenizer = load_model(args.model)

    results = {
        "model": args.model,
        "medqa": eval_medqa(model, tokenizer, args.num_samples),
        "pubmedqa": eval_pubmedqa(model, tokenizer, args.num_samples),
        "medmcqa": eval_medmcqa(model, tokenizer, args.num_samples),
        "noisy_cleanup": eval_noisy_cleanup(model, tokenizer, min(50, args.num_samples)),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*50}")
    print(f"  BENCHMARK RESULTS — {args.model}")
    print(f"{'='*50}")
    for name, res in results.items():
        if name == "model":
            continue
        if "error" in res:
            print(f"  {name:20s} ❌ {res['error']}")
        elif "accuracy" in res:
            print(f"  {name:20s} {res['accuracy']*100:.1f}% ({res['correct']}/{res['total']})")
        elif "json_validity_rate" in res:
            print(f"  {name:20s} {res['json_validity_rate']*100:.1f}% valid JSON ({res['valid']}/{res['total']})")

    print(f"\n💾 Saved to {output_path}")


def compare_results(baseline_path: str, finetuned_path: str):
    """Print a comparison table."""
    with open(baseline_path) as f:
        baseline = json.load(f)
    with open(finetuned_path) as f:
        finetuned = json.load(f)

    print(f"\n{'='*60}")
    print(f"  BENCHMARK COMPARISON")
    print(f"  Baseline: {baseline.get('model', 'unknown')}")
    print(f"  Finetuned: {finetuned.get('model', 'unknown')}")
    print(f"{'='*60}")
    print(f"  {'Benchmark':<20s} {'Baseline':>10s} {'Finetuned':>10s} {'Delta':>10s}")
    print(f"  {'-'*50}")

    for key in ["medqa", "pubmedqa", "medmcqa", "noisy_cleanup"]:
        b = baseline.get(key, {})
        f = finetuned.get(key, {})
        b_score = b.get("accuracy", b.get("json_validity_rate", 0))
        f_score = f.get("accuracy", f.get("json_validity_rate", 0))
        delta = f_score - b_score
        sign = "+" if delta >= 0 else ""
        print(f"  {key:<20s} {b_score*100:>9.1f}% {f_score*100:>9.1f}% {sign}{delta*100:>8.1f}%")

    print(f"\n  {'='*50}")


if __name__ == "__main__":
    main()
