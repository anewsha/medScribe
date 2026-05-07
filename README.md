# MedScribe AI — Ambient Clinical Documentation Assistant

> Gemma 4 at every stage: Data Generation → Clinical Reasoning → Document OCR

## Directory Structure

```
gemma_medical_scribe/
├── README.md
├── requirements.txt
├── data/
│   ├── download_datasets.py      # Download all HuggingFace datasets
│   ├── schemas/                   # Hospital JSON schema templates
│   │   ├── soap_schema.json
│   │   ├── systems_based_schema.json
│   │   └── custom_opd_schema.json
│   └── raw/                       # Downloaded datasets land here
├── data_generation/
│   ├── generate_noisy_data.py     # Gemma 4 Role #1: Generate noisy training pairs
│   ├── generate_from_tabular.py   # Convert tabular data → noisy conversations
│   ├── prompts.py                 # All prompts for data generation
│   └── format_for_training.py     # Convert generated data → Unsloth SFT format
├── training/
│   ├── finetune_gemma4.py         # Main fine-tuning script (run on AMD MI300X)
│   ├── evaluate_benchmarks.py     # MedQA/PubMedQA/MedMCQA benchmarks
│   └── config.py                  # Training hyperparameters
├── inference/
│   ├── asr_pipeline.py            # IndicWhisper / Whisper ASR
│   ├── gemma_inference.py         # Gemma 4 inference with LoRA
│   ├── ocr_pipeline.py            # Gemma 4 vision OCR for patient history
│   └── pipeline.py                # End-to-end pipeline
├── backend/
│   ├── app.py                     # FastAPI server
│   └── models.py                  # Pydantic data models
├── frontend/
│   ├── index.html                 # Main app UI
│   ├── static/
│   │   ├── style.css
│   │   └── app.js
└── scripts/
    └── run_full_pipeline.py       # One-click full pipeline test
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download datasets
```bash
python data/download_datasets.py
```

### 3. Generate synthetic training data (requires GPU)
```bash
python data_generation/generate_noisy_data.py --model unsloth/gemma-4-E4B-it --num_samples 5000
```

### 4. Fine-tune on AMD MI300X
```bash
python training/finetune_gemma4.py --config training/config.py
```

### 5. Run the app
```bash
python backend/app.py
# Open http://localhost:8000 in browser
```
