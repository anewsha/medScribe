# 1. Download datasets
python data/download_datasets.py

# 2. Run baseline benchmarks (BEFORE fine-tuning)
python training/evaluate_benchmarks.py --model unsloth/gemma-4-E4B-it --output results/baseline.json

# 3. Generate synthetic noisy training data (Role #1)
python data_generation/generate_noisy_data.py --num_samples 5000
python data_generation/generate_from_tabular.py --num_samples 2000

# 4. Format for training
python data_generation/format_for_training.py --input data/generated/noisy_training_data.jsonl --output data/generated/training_ready.jsonl

# 5. Fine-tune (Role #2 training)
python training/finetune_gemma4.py

# 6. Run post benchmarks (AFTER fine-tuning)
python training/evaluate_benchmarks.py --model training/outputs/final_adapter --output results/finetuned.json

# 7. Compare
python training/evaluate_benchmarks.py --compare results/baseline.json results/finetuned.json

# 8. Run the app
python backend/app.py

---