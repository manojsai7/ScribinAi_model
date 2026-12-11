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
│   ├── evaluations\                          # Baseline vs tuned WER/CER/medical/name/date/speed reports
│   └── logs\                                 # EC2 / training logs
├── raw_archive\                              # Local cold archive (kept out of training input channels)
├── organize_and_convert.py                   # ID pairing + python-docx -> verbatim .txt
├── build_manifest.py                         # Rebuild raw_transcripts.csv
├── split_dataset.py                          # Silero VAD + faster-whisper anchor splitter (<= 28s, 16 kHz)
├── verify_manifest.py / verify_dataset.py    # Integrity & split-leakage checks
├── qc_dataset.py / restore.py                # Dataset QC & quarantine restore
├── postprocess.py                            # Context-safe Layer-2 clinical dictation post-processing
├── eval_metrics.py / compare_runs.py         # Clinical WER/CER, names/dates/numbers/terms, punct & speed metrics
├── baseline_eval.py                          # Zero-shot & adapter evaluation script
├── train_lora.py                             # Per-doctor LoRA training (128 Mel, -100 mask, en/transcribe locked)
├── requirements.txt / requirements_gpu.txt   # CPU prep deps vs EC2 GPU training deps
└── test_*.py                                 # Unit tests for QC, post-processing, metrics & training guards
```

## Phase 3 EC2 Runbook (`g4dn.xlarge`, 16 GB T4 VRAM, `ap-southeast-1`)

```bash
git clone https://github.com/manojsai7/ScribinAi_model.git
cd ScribinAi_model
pip install -r requirements_gpu.txt

# 1. Sync DC-22248 dataset from S3
aws s3 sync s3://scribinai-dataset/dataset/DC-22248/nov_2026 ./dataset/DC-22248/nov_2026

# 2. Zero-shot baseline (validation + held-out test)
python baseline_eval.py --doctor DC-22248 --batch nov_2026 --splits validation test --model-id openai/whisper-large-v3-turbo --batch-size 4

# 3. Train LoRA on train/ + select checkpoint on validation/ + evaluate on test/
python train_lora.py --doctor DC-22248 --batch nov_2026 --model-id openai/whisper-large-v3-turbo --batch-size 4 --grad-accum 4 --epochs 5 --lr 3e-4 --merge --baseline-summary outputs/evaluations/DC-22248/baseline_whisper-large-v3-turbo_summary.json

# 4. Sync trained weights & evaluation comparison back to S3
aws s3 sync ./models  s3://scribinai-dataset/models
aws s3 sync ./outputs s3://scribinai-dataset/outputs
```

After verifying outputs locally and terminating EC2, purge temporary PHI training/test copies from S3 if required by client data-retention policy.
