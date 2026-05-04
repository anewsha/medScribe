"""
Download all required medical datasets from HuggingFace.
Run this first before data generation or training.

Usage:
    python data/download_datasets.py
    python data/download_datasets.py --only soap  # Download specific dataset
"""

import os
import argparse
from datasets import load_dataset
from pathlib import Path

# Base directory for raw data
RAW_DIR = Path(__file__).parent / "raw"

DATASETS = {
    "soap_dialogues": {
        "id": "omi-health/medical-dialogue-to-soap-summary",
        "description": "10K doctor-patient dialogues with SOAP note summaries (GOLD STANDARD)",
        "split": "train",
    },
    "soap_modified": {
        "id": "Magneto/modified-medical-dialogue-soap-summary",
        "description": "10K enhanced medical dialogue to SOAP pairs",
        "split": "train",
    },
    "know_medical_v2": {
        "id": "knowrohit07/know_medical_dialogue_v2",
        "description": "6.3K general medical conversations",
        "split": "train",
    },
    "medical_wikidoc": {
        "id": "lamhieu/medical_wikidoc_dialogue_en",
        "description": "10K medical dialogues from WikiDoc",
        "split": "train",
    },
    "medical_terms": {
        "id": "lamhieu/medical_terms_dialogue_en",
        "description": "6.8K dialogues focused on medical terminology",
        "split": "train",
    },
    "medical_advice": {
        "id": "lamhieu/medical_advice_dialogue_en",
        "description": "8.6K doctor-patient advice dialogues",
        "split": "train",
    },
    "chatdoctor": {
        "id": "lavita/ChatDoctor-HealthCareMagic-100k",
        "description": "100K real doctor-patient Q&A from HealthCareMagic",
        "split": "train",
    },
    # Benchmarks
    "medqa": {
        "id": "bigbio/med_qa",
        "description": "MedQA USMLE-style questions for benchmarking",
        "split": "test",
        "config": "med_qa_en_4options_source",
    },
    "pubmedqa": {
        "id": "bigbio/pubmed_qa",
        "description": "PubMedQA biomedical reasoning benchmark",
        "split": "test",
        "config": "pubmed_qa_labeled_fold0_source",
    },
    "medmcqa": {
        "id": "medmcqa/medmcqa",
        "description": "MedMCQA Indian medical entrance exam questions",
        "split": "validation",
    },
}


def download_dataset(name: str, info: dict, output_dir: Path):
    """Download a single dataset and save to disk."""
    save_path = output_dir / name
    if save_path.exists():
        print(f"  ⏭️  {name} already exists at {save_path}, skipping...")
        return

    print(f"  📥 Downloading {name}: {info['description']}")
    print(f"     HuggingFace ID: {info['id']}")

    try:
        kwargs = {"split": info.get("split", "train")}
        if "config" in info:
            kwargs["name"] = info["config"]

        ds = load_dataset(info["id"], **kwargs)
        ds.save_to_disk(str(save_path))
        print(f"  ✅ Saved to {save_path} ({len(ds)} examples)")
    except Exception as e:
        print(f"  ❌ Failed to download {name}: {e}")
        print(f"     Try manually: datasets.load_dataset('{info['id']}')")


def main():
    parser = argparse.ArgumentParser(description="Download medical datasets")
    parser.add_argument("--only", type=str, default=None,
                        help="Download only a specific dataset by key name")
    parser.add_argument("--list", action="store_true",
                        help="List all available datasets")
    args = parser.parse_args()

    if args.list:
        print("\nAvailable datasets:")
        for name, info in DATASETS.items():
            print(f"  {name:20s} | {info['id']:50s} | {info['description']}")
        return

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n📂 Downloading datasets to: {RAW_DIR}\n")

    if args.only:
        if args.only not in DATASETS:
            print(f"❌ Unknown dataset: {args.only}")
            print(f"   Available: {', '.join(DATASETS.keys())}")
            return
        download_dataset(args.only, DATASETS[args.only], RAW_DIR)
    else:
        for name, info in DATASETS.items():
            download_dataset(name, info, RAW_DIR)

    print("\n✅ Dataset download complete!")
    print(f"   Location: {RAW_DIR}")
    print(f"   Next step: python data_generation/generate_noisy_data.py")


if __name__ == "__main__":
    main()
