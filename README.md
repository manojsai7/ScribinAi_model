# ScribinAI Medical ASR Pipeline (`B:\ScribinAi_model`)

Organized, HIPAA-conscious, S3-ready data preparation, QC, evaluation, and per-doctor Whisper LoRA training pipeline (Strategy B).

> **Data Safety:** All PHI audio, `.docx`, `.txt`, `.csv`, `dataset/`, `models/`, `outputs/`, and `raw_archive/` directories are excluded via `.gitignore`. Only Python scripts, requirements, and documentation belong in Git.

## Local & S3-Mirrored Layout

```text
B:\ScribinAi_model\
├── dataset\                                  -> Upload to s3://<bucket>/dataset/
│   └── DC-22248\nov_2026\                    # Doctor 1 (DA) — pure Hugging Face AudioFolder
│       ├── train\                            # 479 clips (2.30 hrs, 102 recordings) + metadata.csv (training ONLY)
│       ├── validation\                       # 59 clips  (0.29 hrs, 11 recordings)  + metadata.csv (checkpoint selection ONLY)
│       └── test\                             # 59 clips  (0.29 hrs, 12 recordings)  + metadata.csv (held-out final eval ONLY)
├── models\                                   -> Upload to s3://<bucket>/models/
│   ├── adapters\DC-22248\                    # Per-doctor LoRA adapter weights
│   └── merged\DC-22248\                      # Merged inference weights
├── outputs\                                  -> Upload to s3://<bucket>/outputs/
│   ├── qc\DC-22248\nov_2026\                 # dataset_manifest.csv, qc_metrics.csv, flagged.csv, rejected.csv
│   ├── evaluations\                          # Baseline vs tuned raw & postprocessed reports + comparison
│   └── logs\                                 # EC2 / training logs
├── raw_archive\                              # Local cold archive (kept out of training channels)
├── postprocess.py                            # Context-safe Layer-2 repair (header names, spoken commands, M/D/YY dates)
├── keyword_tools.py                          # Domain keyword coverage, prompt budgeting, and near-miss repair
├── eval_metrics.py / compare_runs.py         # Clinical WER/CER, names/dates/numbers/terms, positional punct & speed metrics
├── baseline_eval.py                          # Zero-shot & adapter evaluation (requires --final for test/)
├── train_lora.py                             # Per-doctor LoRA trainer (128 Mel, -100 mask, fp32 LoRA, en/transcribe locked)
├── verify_manifest.py / verify_dataset.py    # Integrity & split-leakage verification
├── qc_dataset.py / restore.py                # Dataset QC & quarantine restore
├── requirements.txt / requirements_gpu.txt   # CPU prep deps vs EC2 GPU training deps
└── test_*.py                                 # Full pytest + unittest verification suite
```

## Phase 3 EC2 Runbook (`g4dn.xlarge`, 16 GB T4 VRAM, `ap-southeast-1`)

```bash
git clone https://github.com/manojsai7/ScribinAi_model.git
cd ScribinAi_model
pip install -r requirements_gpu.txt

# 1. Sync DC-22248 dataset + QC metadata from S3
aws s3 sync s3://scribinai-dataset/dataset/DC-22248/nov_2026 ./dataset/DC-22248/nov_2026
aws s3 sync s3://scribinai-dataset/outputs/qc/DC-22248/nov_2026 ./outputs/qc/DC-22248/nov_2026

# 2. Optional 1-step GPU smoke test (~30 sec, verifies T4 FP16, 128 Mel bins, collator & checkpoint save)
python train_lora.py --doctor DC-22248 --batch nov_2026 --dry-run --batch-size 4 --grad-accum 4

# 3. Zero-shot baseline on validation + held-out test
python baseline_eval.py --doctor DC-22248 --batch nov_2026 --model-id openai/whisper-large-v3-turbo --splits validation test --final --batch-size 4

# 4. Train per-doctor LoRA (train/ only; checkpoint picked on validation/ raw wer_strict; exports adapter + merged)
python train_lora.py --doctor DC-22248 --batch nov_2026 --model-id openai/whisper-large-v3-turbo --batch-size 4 --grad-accum 4 --epochs 5 --lr 3e-4 --merge

# 5. Evaluate trained LoRA on the EXACT same validation + held-out test path & generate Before-vs-After report
python baseline_eval.py --doctor DC-22248 --batch nov_2026 --model-id openai/whisper-large-v3-turbo --adapter models/adapters/DC-22248 --splits validation test --final --batch-size 4
python compare_runs.py --baseline outputs/evaluations/DC-22248/baseline_whisper-large-v3-turbo/metrics.json --finetuned outputs/evaluations/DC-22248/lora_whisper-large-v3-turbo/metrics.json --split test --mode raw

# 6. Upload trained weights & evaluation reports back to S3
aws s3 sync ./models  s3://scribinai-dataset/models
aws s3 sync ./outputs s3://scribinai-dataset/outputs
```

Terminate EC2 immediately after step 6, and purge temporary PHI copies from S3 after testing as required.
