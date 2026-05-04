"""
Generate noisy conversations from tabular/structured patient data.
Takes structured medical records and creates realistic messy conversations.

Usage:
    python data_generation/generate_from_tabular.py \
        --model unsloth/gemma-4-E4B-it \
        --num_samples 2000 \
        --output data/generated/tabular_noisy_data.jsonl
"""

import json
import argparse
import random
from pathlib import Path
from tqdm import tqdm

from data_generation.prompts import (
    TABULAR_TO_CONVERSATION_SYSTEM, TABULAR_TO_CONVERSATION_USER,
    CLEAN_OUTPUT_SYSTEM, CLEAN_OUTPUT_USER,
)

# Sample tabular patient records for generation
SAMPLE_PATIENT_RECORDS = [
    {
        "age": "45", "gender": "Male",
        "chief_complaint": "Chest pain for 3 days",
        "diagnoses": ["Suspected Angina Pectoris"],
        "medications": [
            {"name": "Aspirin", "dose": "75mg", "frequency": "OD"},
            {"name": "Atorvastatin", "dose": "20mg", "frequency": "OD"},
        ],
        "family_history": "Father - MI at 55",
        "vitals": {"BP": "140/90", "HR": "88", "SpO2": "97%"},
        "investigations": ["ECG", "Cardiac enzymes"],
    },
    {
        "age": "32", "gender": "Female",
        "chief_complaint": "Severe headache for 1 week",
        "diagnoses": ["Migraine with aura"],
        "medications": [
            {"name": "Sumatriptan", "dose": "50mg", "frequency": "PRN"},
            {"name": "Propranolol", "dose": "40mg", "frequency": "BD"},
        ],
        "history": "Known migraineur for 5 years. OCP use.",
        "investigations": ["CT Head if worsens"],
    },
    {
        "age": "58", "gender": "Male",
        "chief_complaint": "Increasing breathlessness for 2 weeks",
        "diagnoses": ["COPD exacerbation", "Type 2 Diabetes"],
        "medications": [
            {"name": "Salbutamol inhaler", "dose": "100mcg", "frequency": "PRN"},
            {"name": "Tiotropium", "dose": "18mcg", "frequency": "OD"},
            {"name": "Metformin", "dose": "500mg", "frequency": "BD"},
            {"name": "Prednisolone", "dose": "30mg", "frequency": "OD x 5 days"},
        ],
        "smoking_history": "30 pack-years, quit 2 years ago",
        "investigations": ["CXR", "ABG", "Spirometry"],
    },
    {
        "age": "28", "gender": "Female",
        "chief_complaint": "Fever and body aches for 4 days",
        "diagnoses": ["Dengue fever (suspected)"],
        "medications": [
            {"name": "Paracetamol", "dose": "500mg", "frequency": "TDS"},
        ],
        "vitals": {"BP": "100/70", "HR": "100", "Temp": "102°F", "Platelets": "90,000"},
        "investigations": ["NS1 Antigen", "Dengue IgM/IgG", "CBC daily"],
        "advice": ["Adequate hydration", "Avoid NSAIDs", "Monitor for warning signs"],
    },
    {
        "age": "65", "gender": "Male",
        "chief_complaint": "Burning urination and frequency for 3 days",
        "diagnoses": ["Urinary tract infection", "Benign prostatic hyperplasia"],
        "medications": [
            {"name": "Ciprofloxacin", "dose": "500mg", "frequency": "BD x 7 days"},
            {"name": "Tamsulosin", "dose": "0.4mg", "frequency": "OD"},
        ],
        "past_history": "Hypertension on Amlodipine 5mg",
        "investigations": ["Urine R/M", "Urine C/S", "USG KUB", "PSA"],
    },
    {
        "age": "40", "gender": "Female",
        "chief_complaint": "Joint pain and swelling in hands for 6 months",
        "diagnoses": ["Rheumatoid Arthritis"],
        "medications": [
            {"name": "Methotrexate", "dose": "15mg", "frequency": "weekly"},
            {"name": "Folic acid", "dose": "5mg", "frequency": "weekly (next day)"},
            {"name": "Hydroxychloroquine", "dose": "200mg", "frequency": "BD"},
            {"name": "Prednisolone", "dose": "10mg", "frequency": "OD (tapering)"},
        ],
        "investigations": ["RA Factor", "Anti-CCP", "ESR", "CRP", "X-ray hands"],
    },
    {
        "age": "7", "gender": "Male",
        "chief_complaint": "Cough and cold for 5 days, fever since yesterday",
        "diagnoses": ["Acute upper respiratory infection"],
        "medications": [
            {"name": "Amoxicillin syrup", "dose": "250mg", "frequency": "TDS x 5 days"},
            {"name": "Paracetamol syrup", "dose": "5ml", "frequency": "SOS for fever"},
            {"name": "Cetirizine syrup", "dose": "2.5ml", "frequency": "OD"},
        ],
        "weight": "22 kg",
        "advice": ["Steam inhalation", "Warm fluids", "Follow up if not better in 3 days"],
    },
    {
        "age": "52", "gender": "Female",
        "chief_complaint": "Excessive thirst and frequent urination for 1 month",
        "diagnoses": ["Type 2 Diabetes Mellitus (newly diagnosed)"],
        "medications": [
            {"name": "Metformin", "dose": "500mg", "frequency": "BD"},
        ],
        "vitals": {"BP": "130/85", "Weight": "78 kg", "BMI": "31.2"},
        "investigations": ["FBS", "PPBS", "HbA1c", "Lipid profile", "Renal function"],
        "advice": ["Diet modification", "30 min daily walking", "Reduce carbohydrates"],
    },
]


def load_model(model_name: str):
    from unsloth import FastModel
    print(f"📦 Loading {model_name}...")
    model, tokenizer = FastModel.from_pretrained(
        model_name=model_name, max_seq_length=8192, dtype=None, load_in_4bit=True,
    )
    return model, tokenizer


def generate_response(model, tokenizer, system: str, user: str,
                      max_tokens: int = 2048, temp: float = 0.85) -> str:
    messages = [{"role": "user", "content": f"{system}\n\n{user}"}]
    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=max_tokens, temperature=temp,
                             do_sample=True, top_p=0.9, repetition_penalty=1.1)
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def generate_from_record(model, tokenizer, record: dict, schema: dict) -> dict:
    """Generate a noisy conversation from a structured patient record."""
    record_str = json.dumps(record, indent=2)

    # Step 1: Generate noisy conversation from tabular data
    user_prompt = TABULAR_TO_CONVERSATION_USER.format(patient_data=record_str)
    noisy_convo = generate_response(model, tokenizer, TABULAR_TO_CONVERSATION_SYSTEM, user_prompt)

    # Step 2: Generate clean structured output
    schema_str = json.dumps(schema, indent=2)
    clean_user = f"HOSPITAL SCHEMA:\n{schema_str}\n\nNOISY TRANSCRIPT:\n{noisy_convo}\n\nGenerate structured clinical notes as JSON."

    from data_generation.prompts import CLEAN_OUTPUT_SYSTEM
    clean_output = generate_response(model, tokenizer, CLEAN_OUTPUT_SYSTEM, clean_user,
                                      max_tokens=2048, temp=0.3)

    # Validate JSON
    try:
        parsed = json.loads(clean_output)
    except:
        import re
        match = re.search(r'\{[\s\S]*\}', clean_output)
        if match:
            try:
                parsed = json.loads(match.group())
                clean_output = json.dumps(parsed)
            except:
                return None
        else:
            return None

    return {
        "source_record": record,
        "noisy_transcript": noisy_convo,
        "structured_output": clean_output,
        "schema_name": schema.get("schema_name", "unknown"),
    }


def main():
    parser = argparse.ArgumentParser(description="Generate noisy data from tabular records")
    parser.add_argument("--model", type=str, default="unsloth/gemma-4-E4B-it")
    parser.add_argument("--num_samples", type=int, default=2000)
    parser.add_argument("--output", type=str, default="data/generated/tabular_noisy_data.jsonl")
    args = parser.parse_args()

    # Load schemas
    schema_dir = Path(__file__).parent.parent / "data" / "schemas"
    schemas = []
    for f in schema_dir.glob("*.json"):
        with open(f) as fh:
            schemas.append(json.load(fh))

    model, tokenizer = load_model(args.model)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n🔄 Generating {args.num_samples} samples from tabular data...")
    successful = 0

    with open(output_path, "w", encoding="utf-8") as f:
        for i in tqdm(range(args.num_samples), desc="Generating"):
            record = random.choice(SAMPLE_PATIENT_RECORDS)
            schema = random.choice(schemas)

            pair = generate_from_record(model, tokenizer, record, schema)
            if pair:
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")
                successful += 1

    print(f"\n✅ Generated {successful}/{args.num_samples} samples → {output_path}")


if __name__ == "__main__":
    main()
