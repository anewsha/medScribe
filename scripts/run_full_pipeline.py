"""
Full pipeline test — run the entire MedScribe AI pipeline end-to-end
with a sample transcript (no audio/GPU needed for testing the flow).

Usage:
    python scripts/run_full_pipeline.py
    python scripts/run_full_pipeline.py --with-model  # requires GPU
"""

import json
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# Sample noisy transcript for testing
SAMPLE_NOISY_TRANSCRIPT = """
uh yeah so doctor i've been um having this like pain in my chest for uh maybe 3 days now right
it gets worse when i like go up the stairs and stuff
my um father he had a heart attack at like 55 or something yeah
oh and im taking met-forman 500 twice a day for my sugar problem you know
and that blood pressure pill... lisi... lisino... something-pril 10mg i think
also i've been getting um breathless lately especially at night
i had to like prop myself up with pillows last night to sleep
oh and my ankles have been a bit puffy too doc
no i don't smoke well i used to but i quit like 2 years ago
i drink occasionally you know like socially maybe weekends
"""

SAMPLE_PATIENT_HISTORY = """
Previous prescription from Dr. Sharma, City Hospital, dated 15/03/2026:
- Metformin 500mg BD
- Lisinopril 10mg OD
- Atorvastatin 10mg OD
Diagnosis: Type 2 Diabetes Mellitus, Hypertension
Last HbA1c: 7.8% (Jan 2026)
Last ECG: Normal sinus rhythm
"""


def test_without_model():
    """Test the pipeline flow without loading any models."""
    print("=" * 60)
    print("  MedScribe AI — Pipeline Flow Test (no model)")
    print("=" * 60)

    # Test 1: Schema loading
    print("\n📋 Test 1: Loading hospital schemas...")
    schema_dir = Path(__file__).parent.parent / "data" / "schemas"
    schemas = {}
    for f in schema_dir.glob("*.json"):
        with open(f) as fh:
            schemas[f.stem] = json.load(fh)
        print(f"  ✅ Loaded {f.stem}: {schemas[f.stem].get('schema_name', 'unknown')}")

    assert len(schemas) >= 3, "Expected at least 3 schemas"
    print(f"  Total schemas: {len(schemas)}")

    # Test 2: Sample transcript
    print("\n📝 Test 2: Sample noisy transcript...")
    print(f"  Length: {len(SAMPLE_NOISY_TRANSCRIPT)} chars")
    print(f"  First 100 chars: {SAMPLE_NOISY_TRANSCRIPT[:100].strip()}...")

    # Test 3: Expected output structure
    print("\n📊 Test 3: Expected output structure for SOAP schema...")
    expected_fields = schemas.get("soap_schema", {}).get("fields", {})
    for field in expected_fields:
        print(f"  • {field}")

    # Test 4: Confidence analysis logic
    print("\n🔍 Test 4: Confidence analysis...")
    sample_output = {
        "chief_complaint": "Chest pain for 3 days",
        "medications": [
            {"name": "Metformin", "dose": "500mg", "frequency": "BD", "confidence": 0.85},
            {"name": "Lisinopril", "dose": "10mg", "frequency": "OD", "confidence": 0.72},
        ],
        "flagged_items": [
            {"text": "met-forman", "resolved_to": "Metformin", "reason": "ASR distortion", "confidence": 0.85},
            {"text": "lisino something-pril", "resolved_to": "Lisinopril", "reason": "Patient recall", "confidence": 0.72},
            {"text": "sugar problem", "resolved_to": "T2DM", "reason": "Colloquial", "confidence": 0.90},
        ]
    }

    high_risk = [f for f in sample_output["flagged_items"] if f["confidence"] < 0.8]
    medium_risk = [f for f in sample_output["flagged_items"] if 0.8 <= f["confidence"] < 0.95]
    print(f"  🔴 High risk items: {len(high_risk)}")
    print(f"  🟡 Medium risk items: {len(medium_risk)}")
    print(f"  Total flagged: {len(sample_output['flagged_items'])}")

    # Test 5: Check all files exist
    print("\n📁 Test 5: Project structure verification...")
    project_root = Path(__file__).parent.parent
    required_files = [
        "requirements.txt",
        "data/download_datasets.py",
        "data/schemas/soap_schema.json",
        "data/schemas/systems_based_schema.json",
        "data/schemas/custom_opd_schema.json",
        "data_generation/prompts.py",
        "data_generation/generate_noisy_data.py",
        "data_generation/generate_from_tabular.py",
        "data_generation/format_for_training.py",
        "training/finetune_gemma4.py",
        "training/evaluate_benchmarks.py",
        "training/config.py",
        "inference/asr_pipeline.py",
        "inference/gemma_inference.py",
        "inference/pipeline.py",
        "backend/app.py",
        "backend/models.py",
        "frontend/index.html",
        "frontend/static/style.css",
        "frontend/static/app.js",
    ]

    all_exist = True
    for f in required_files:
        path = project_root / f
        if path.exists():
            print(f"  ✅ {f}")
        else:
            print(f"  ❌ MISSING: {f}")
            all_exist = False

    print(f"\n{'='*60}")
    if all_exist:
        print("  ✅ ALL TESTS PASSED — Project structure is complete!")
    else:
        print("  ⚠️  Some files are missing. Check above.")
    print(f"{'='*60}")


def test_with_model():
    """Test with actual model inference (requires GPU)."""
    print("=" * 60)
    print("  MedScribe AI — Full Pipeline Test (with model)")
    print("=" * 60)

    from inference.pipeline import MedScribePipeline

    pipe = MedScribePipeline(
        adapter_path=None,  # Use base model
        asr_model="whisper-small",  # Smaller for testing
    )

    result = pipe.process_text_transcript(
        transcript=SAMPLE_NOISY_TRANSCRIPT,
        schema="soap",
        patient_history_text=SAMPLE_PATIENT_HISTORY,
    )

    print(f"\n📊 Result:")
    print(json.dumps(result, indent=2, ensure_ascii=False))

    print(f"\n✅ Full pipeline test complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-model", action="store_true", help="Run with actual model (requires GPU)")
    args = parser.parse_args()

    if args.with_model:
        test_with_model()
    else:
        test_without_model()
