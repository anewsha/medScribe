"""
MedScribe AI — ALL-IN-ONE Training Script for AMD MI300X
========================================================
Single file: downloads data, generates synthetic noisy pairs,
fine-tunes Gemma 4, runs benchmarks.

Usage:
    python3 medscribe_train.py --step all        # Run everything
    python3 medscribe_train.py --step download    # Just download datasets
    python3 medscribe_train.py --step generate    # Just generate noisy data
    python3 medscribe_train.py --step train       # Just fine-tune
    python3 medscribe_train.py --step benchmark   # Just run benchmarks
"""

import os, json, re, random, argparse, time
from pathlib import Path
from tqdm import tqdm

os.environ["TOKENIZERS_PARALLELISM"] = "false"
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
GEN_DIR = DATA_DIR / "generated"
RESULTS_DIR = BASE_DIR / "results"
OUTPUT_DIR = BASE_DIR / "training" / "outputs"

for d in [GEN_DIR, RESULTS_DIR, OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════════════
# STEP 1: DOWNLOAD DATASETS
# ═══════════════════════════════════════════════════════════════

DATASETS = {
    "soap": ("omi-health/medical-dialogue-to-soap-summary", "train", None),
    "soap_mod": ("Magneto/modified-medical-dialogue-soap-summary", "train", None),
    "chatdoctor": ("lavita/ChatDoctor-HealthCareMagic-100k", "train", None),
    "medqa": ("bigbio/med_qa", "test", "med_qa_en_4options_source"),
    "medmcqa": ("medmcqa/medmcqa", "validation", None),
}

def step_download():
    from datasets import load_dataset
    print("\n" + "="*60)
    print("  STEP 1: Downloading Datasets")
    print("="*60)
    raw_dir = DATA_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for name, (hf_id, split, config) in DATASETS.items():
        save_path = raw_dir / name
        if save_path.exists():
            print(f"  ⏭️  {name} exists, skipping")
            continue
        print(f"  📥 {name}: {hf_id}")
        try:
            kwargs = {"split": split}
            if config:
                kwargs["name"] = config
            ds = load_dataset(hf_id, **kwargs)
            ds.save_to_disk(str(save_path))
            print(f"     ✅ {len(ds)} examples saved")
        except Exception as e:
            print(f"     ❌ Failed: {e}")

# ═══════════════════════════════════════════════════════════════
# STEP 2: GENERATE SYNTHETIC NOISY TRAINING DATA (Gemma 4 Role #1)
# ═══════════════════════════════════════════════════════════════

NOISE_SYSTEM = """You simulate a noisy ASR transcript. Take this clean medical dialogue and make it realistic:
1. Add filler words (um, uh, so, like, you know)
2. Botch 30-50% of medical terms phonetically (metformin→met-forman, lisinopril→lisino-pril)
3. Randomly omit 1-3 details patients forget (exact dose, duration)
4. Add [inaudible], repeated words, incomplete sentences
5. Use colloquial terms (sugar for diabetes, BP for blood pressure)
Keep medical MEANING intact. Output ONLY the noisy transcript, no headers."""

CLEAN_SYSTEM = """You are MedScribe AI. Given a noisy ASR transcript with filler words, botched medical terms, and missing details:
1. Extract ALL clinical information
2. Correct medical terminology from context
3. Output as JSON with these fields: chief_complaint, history_of_present_illness, past_medical_history, medications (array with name/dose/frequency/confidence), assessment, plan (array), flagged_items (array with text/resolved_to/reason/confidence)
4. For EVERY medication/diagnosis, add confidence 0.0-1.0. Flag items with confidence < 0.95.
Output ONLY valid JSON."""

def load_gemma4_for_generation(model_name="unsloth/gemma-4-E4B-it"):
    """Load model — try Unsloth first, fallback to HF."""
    try:
        from unsloth import FastModel
        print(f"  Loading with Unsloth: {model_name}")
        model, tokenizer = FastModel.from_pretrained(
            model_name=model_name, max_seq_length=8192, dtype=None, load_in_4bit=True)
        return model, tokenizer, "unsloth"
    except Exception as e:
        print(f"  Unsloth failed ({e}), using HuggingFace...")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-e4b-it")
        model = AutoModelForCausalLM.from_pretrained(
            "google/gemma-4-e4b-it", torch_dtype=torch.bfloat16, device_map="auto")
        return model, tokenizer, "hf"

def gen_response(model, tokenizer, backend, system, user, max_tokens=2048, temp=0.8):
    messages = [{"role": "user", "content": f"{system}\n\n{user}"}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_tokens, temperature=temp,
                         do_sample=True, top_p=0.9, repetition_penalty=1.1)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def extract_dialogues(max_samples=5000):
    """Load clean dialogues from downloaded datasets."""
    from datasets import load_from_disk
    dialogues = []
    raw = DATA_DIR / "raw"

    # SOAP dialogues (best quality)
    for ds_name in ["soap", "soap_mod"]:
        path = raw / ds_name
        if not path.exists():
            continue
        ds = load_from_disk(str(path))
        for row in ds:
            d = row.get("dialogue", row.get("input", row.get("conversation", "")))
            s = row.get("soap", row.get("output", row.get("summary", "")))
            if d:
                dialogues.append({"dialogue": d, "soap": s})

    # ChatDoctor
    path = raw / "chatdoctor"
    if path.exists():
        ds = load_from_disk(str(path))
        for row in list(ds)[:min(3000, len(ds))]:
            inst = row.get("instruction", row.get("input", ""))
            out = row.get("output", row.get("response", ""))
            if inst and out:
                dialogues.append({"dialogue": f"Patient: {inst}\nDoctor: {out}", "soap": None})

    random.shuffle(dialogues)
    return dialogues[:max_samples]

def step_generate(num_samples=3000):
    print("\n" + "="*60)
    print("  STEP 2: Generating Synthetic Noisy Training Data")
    print(f"  Target: {num_samples} pairs (Gemma 4 Role #1)")
    print("="*60)

    dialogues = extract_dialogues(num_samples)
    if not dialogues:
        print("  ❌ No dialogues found. Run --step download first!")
        return
    print(f"  Loaded {len(dialogues)} clean dialogues")

    model, tokenizer, backend = load_gemma4_for_generation()
    output_file = GEN_DIR / "noisy_training_data.jsonl"
    ok, fail = 0, 0

    with open(output_file, "w", encoding="utf-8") as f:
        for i, item in enumerate(tqdm(dialogues[:num_samples], desc="Generating")):
            try:
                # Generate noisy transcript
                noisy = gen_response(model, tokenizer, backend, NOISE_SYSTEM,
                    f"Transform this into a noisy ASR transcript:\n\n{item['dialogue'][:2000]}")

                # Generate clean structured output from noisy
                clean = gen_response(model, tokenizer, backend, CLEAN_SYSTEM,
                    f"NOISY TRANSCRIPT:\n{noisy}", max_tokens=2048, temp=0.2)

                # Validate JSON
                try:
                    parsed = json.loads(clean)
                except json.JSONDecodeError:
                    m = re.search(r'\{[\s\S]*\}', clean)
                    if m:
                        parsed = json.loads(m.group())
                        clean = json.dumps(parsed)
                    else:
                        fail += 1; continue

                pair = {"noisy_transcript": noisy, "structured_output": clean,
                        "clean_dialogue": item["dialogue"][:1500]}
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")
                ok += 1
            except Exception as e:
                fail += 1
                if fail % 50 == 0:
                    print(f"  ⚠️  {fail} failures so far, latest: {e}")

            if (i+1) % 100 == 0:
                print(f"  📈 {ok} ok, {fail} failed out of {i+1}")

    print(f"\n  ✅ Generated {ok} pairs ({fail} failed) → {output_file}")

    # Format for Unsloth SFT
    _format_for_training(output_file)

def _format_for_training(input_file):
    """Convert to Unsloth chat format."""
    train_file = GEN_DIR / "train.jsonl"
    val_file = GEN_DIR / "val.jsonl"
    examples = []

    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            pair = json.loads(line)
            examples.append({
                "conversations": [
                    {"role": "system", "content": "You are MedScribe AI. You receive noisy ASR transcripts of doctor-patient consultations containing filler words, mispronounced medical terms, and missing details. Extract all clinical information, correct terminology, output structured JSON. Flag items with confidence < 0.95."},
                    {"role": "user", "content": pair["noisy_transcript"]},
                    {"role": "assistant", "content": pair["structured_output"]},
                ]
            })

    random.shuffle(examples)
    split = int(len(examples) * 0.95)

    with open(train_file, "w", encoding="utf-8") as f:
        for ex in examples[:split]:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with open(val_file, "w", encoding="utf-8") as f:
        for ex in examples[split:]:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"  📊 Train: {split} → {train_file}")
    print(f"  📊 Val: {len(examples)-split} → {val_file}")

# ═══════════════════════════════════════════════════════════════
# STEP 3: FINE-TUNE
# ═══════════════════════════════════════════════════════════════

def step_train(epochs=3, lr=2e-4, batch_size=4, lora_r=32):
    print("\n" + "="*60)
    print("  STEP 3: Fine-Tuning Gemma 4 E4B")
    print(f"  Epochs: {epochs} | LR: {lr} | Batch: {batch_size} | LoRA r={lora_r}")
    print("="*60)

    train_file = GEN_DIR / "train.jsonl"
    if not train_file.exists():
        print("  ❌ No training data! Run --step generate first.")
        return

    # Load data
    from datasets import Dataset
    train_data = []
    with open(train_file) as f:
        for line in f:
            if line.strip():
                train_data.append(json.loads(line))
    train_dataset = Dataset.from_list(train_data)
    print(f"  Training examples: {len(train_dataset)}")

    val_file = GEN_DIR / "val.jsonl"
    val_dataset = None
    if val_file.exists():
        val_data = []
        with open(val_file) as f:
            for line in f:
                if line.strip():
                    val_data.append(json.loads(line))
        val_dataset = Dataset.from_list(val_data)
        print(f"  Validation examples: {len(val_dataset)}")

    # Load model — try Unsloth, fallback to PEFT
    try:
        from unsloth import FastModel
        print("\n  📦 Loading model with Unsloth...")
        model, tokenizer = FastModel.from_pretrained(
            model_name="unsloth/gemma-4-E4B-it",
            max_seq_length=8192, dtype=None, load_in_4bit=True)

        model = FastModel.get_peft_model(model, r=lora_r, lora_alpha=lora_r*2,
            lora_dropout=0.05,
            target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
            use_gradient_checkpointing="unsloth", max_seq_length=8192)
        using_unsloth = True
    except Exception as e:
        print(f"  ⚠️ Unsloth failed: {e}")
        print("  📦 Loading with HuggingFace PEFT (fallback)...")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model

        bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                         bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-e4b-it")
        model = AutoModelForCausalLM.from_pretrained("google/gemma-4-e4b-it",
            quantization_config=bnb_config, device_map="auto", torch_dtype=torch.bfloat16)
        model.gradient_checkpointing_enable()

        lora_config = LoraConfig(r=lora_r, lora_alpha=lora_r*2, lora_dropout=0.05,
            target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
            task_type="CAUSAL_LM")
        model = get_peft_model(model, lora_config)
        using_unsloth = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    # Train
    from trl import SFTTrainer
    from transformers import TrainingArguments

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        optim="adamw_8bit" if using_unsloth else "adamw_torch",
        logging_steps=10,
        save_steps=200,
        save_total_limit=3,
        bf16=True,
        report_to="none",
        eval_strategy="steps" if val_dataset else "no",
        eval_steps=200 if val_dataset else None,
    )

    trainer = SFTTrainer(
        model=model, tokenizer=tokenizer,
        train_dataset=train_dataset, eval_dataset=val_dataset,
        args=training_args, max_seq_length=8192)

    print(f"\n  🚀 Training started!")
    start = time.time()
    trainer.train()
    elapsed = time.time() - start
    print(f"\n  ⏱️  Training took {elapsed/3600:.1f} hours")

    # Save
    adapter_dir = OUTPUT_DIR / "final_adapter"
    print(f"  💾 Saving adapter → {adapter_dir}")
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    if using_unsloth:
        try:
            merged_dir = OUTPUT_DIR / "merged_model"
            print(f"  💾 Saving merged model → {merged_dir}")
            model.save_pretrained_merged(str(merged_dir), tokenizer)
        except:
            print("  ⚠️  Merged save failed (adapter saved successfully)")

    print(f"\n  ✅ Fine-tuning complete!")

# ═══════════════════════════════════════════════════════════════
# STEP 4: BENCHMARKS
# ═══════════════════════════════════════════════════════════════

def step_benchmark(model_path="unsloth/gemma-4-E4B-it", output_name="baseline", n=100):
    print("\n" + "="*60)
    print(f"  STEP 4: Benchmarks — {model_path}")
    print("="*60)

    from datasets import load_from_disk, load_dataset

    # Load model
    try:
        from unsloth import FastModel
        model, tokenizer = FastModel.from_pretrained(
            model_name=model_path, max_seq_length=4096, dtype=None, load_in_4bit=True)
        FastModel.for_inference(model)
    except:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="auto")

    def gen_short(prompt, max_tok=16):
        msgs = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tokenizer(text, return_tensors="pt").to(model.device)
        out = model.generate(**inp, max_new_tokens=max_tok, temperature=0.0, do_sample=False)
        return tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    results = {"model": model_path}

    # MedMCQA
    print("\n  📊 MedMCQA...")
    try:
        ds_path = DATA_DIR / "raw" / "medmcqa"
        ds = load_from_disk(str(ds_path)) if ds_path.exists() else load_dataset("medmcqa/medmcqa", split="validation")
        ds = ds.shuffle(seed=42).select(range(min(n, len(ds))))
        correct = 0
        for row in tqdm(ds, desc="MedMCQA"):
            prompt = f"Answer with just A, B, C, or D.\n\nQ: {row['question']}\nA. {row['opa']}\nB. {row['opb']}\nC. {row['opc']}\nD. {row['opd']}\n\nAnswer:"
            resp = gen_short(prompt, 8)
            pred = next((c for c in resp.upper() if c in "ABCD"), None)
            if pred == {0:"A",1:"B",2:"C",3:"D"}.get(row.get("cop", -1)):
                correct += 1
        results["medmcqa"] = {"accuracy": correct/len(ds), "correct": correct, "total": len(ds)}
        print(f"     {correct}/{len(ds)} = {correct/len(ds)*100:.1f}%")
    except Exception as e:
        results["medmcqa"] = {"error": str(e)}
        print(f"     ❌ {e}")

    # Noisy cleanup test
    print("\n  📊 Noisy→Clean JSON validity...")
    val_file = GEN_DIR / "val.jsonl"
    if val_file.exists():
        val = [json.loads(l) for l in open(val_file) if l.strip()][:min(30, n)]
        valid = 0
        for ex in tqdm(val, desc="Noisy→Clean"):
            c = ex["conversations"]
            resp = gen_short(f"{c[0]['content']}\n\n{c[1]['content']}", 1024)
            try:
                json.loads(resp)
                valid += 1
            except:
                m = re.search(r'\{[\s\S]*\}', resp)
                if m:
                    try: json.loads(m.group()); valid += 1
                    except: pass
        results["noisy_cleanup"] = {"json_valid_rate": valid/len(val), "valid": valid, "total": len(val)}
        print(f"     {valid}/{len(val)} = {valid/len(val)*100:.1f}% valid JSON")
    else:
        results["noisy_cleanup"] = {"error": "No val data yet"}

    # Save
    out_file = RESULTS_DIR / f"{output_name}.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  💾 Results → {out_file}")
    return results

def step_compare():
    baseline_f = RESULTS_DIR / "baseline.json"
    finetuned_f = RESULTS_DIR / "finetuned.json"
    if not baseline_f.exists() or not finetuned_f.exists():
        print("  ❌ Need both baseline.json and finetuned.json")
        return
    b = json.load(open(baseline_f))
    ft = json.load(open(finetuned_f))
    print("\n" + "="*60)
    print("  BENCHMARK COMPARISON")
    print("="*60)
    print(f"  {'Metric':<25s} {'Baseline':>10s} {'Finetuned':>10s} {'Delta':>10s}")
    print(f"  {'-'*55}")
    for key in ["medmcqa", "noisy_cleanup"]:
        bv = b.get(key, {}).get("accuracy", b.get(key, {}).get("json_valid_rate", 0))
        fv = ft.get(key, {}).get("accuracy", ft.get(key, {}).get("json_valid_rate", 0))
        d = fv - bv
        print(f"  {key:<25s} {bv*100:>9.1f}% {fv*100:>9.1f}% {'+' if d>=0 else ''}{d*100:>8.1f}%")

# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MedScribe AI Training Pipeline")
    parser.add_argument("--step", type=str, default="all",
        choices=["all", "download", "generate", "train", "benchmark", "benchmark_ft", "compare"])
    parser.add_argument("--num_samples", type=int, default=3000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--benchmark_n", type=int, default=100)
    args = parser.parse_args()

    if args.step in ["all", "download"]:
        step_download()
    if args.step in ["all", "benchmark"]:
        step_benchmark("unsloth/gemma-4-E4B-it", "baseline", args.benchmark_n)
    if args.step in ["all", "generate"]:
        step_generate(args.num_samples)
    if args.step in ["all", "train"]:
        step_train(args.epochs, args.lr, args.batch_size, args.lora_r)
    if args.step in ["all", "benchmark_ft"]:
        adapter = str(OUTPUT_DIR / "final_adapter")
        step_benchmark(adapter, "finetuned", args.benchmark_n)
    if args.step in ["all", "compare"]:
        step_compare()
