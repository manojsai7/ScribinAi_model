# ScribinAI Medical ASR Pipeline (`B:\ScribinAi_model`)

Organized, HIPAA-conscious, S3-ready data preparation and QC workspace for per-doctor Whisper LoRA fine-tuning (Strategy B).

> **Data Safety:** All PHI audio, `.docx`, `.txt`, `.csv`, `dataset/`, `models/`, `outputs/`, and `raw_archive/` directories are strictly excluded via `.gitignore`. Only Python scripts, requirements, and documentation belong in Git.

## Local & S3-Mirrored Layout

```text
B:\ScribinAi_model\
├── dataset\                                  -> Upload to s3://<bucket>/dataset/
│   └── DC-22248\nov_2026\                    # Doctor 1 (DA) — pure Hugging Face AudioFolder
│       ├── train\                            # 479 clips (2.30 hrs, 102 recordings) + metadata.csv
│       ├── validation\                       # 59 clips  (0.29 hrs, 11 recordings)  + metadata.csv
│       └── test\                             # 59 clips  (0.29 hrs, 12 recordings, held out) + metadata.csv
├── models\                                   -> Upload to s3://<bucket>/models/
│   ├── adapters\DC-22248\                    # Per-doctor LoRA adapter weights
│   └── merged\DC-22248\                      # Merged / CTranslate2 inference models
├── outputs\                                  -> Upload to s3://<bucket>/outputs/
│   ├── qc\DC-22248\nov_2026\                 # dataset_manifest.csv, qc_metrics.csv, flagged.csv, rejected.csv
│   ├── evaluations\                          # Baseline vs tuned WER/CER/header accuracy reports
│   └── logs\                                 # SageMaker / EC2 training logs
├── raw_archive\                              # Local cold archive (optional encrypted S3 backup)
│   ├── client_original\                      # Untouched source downloads (Applebaum/, nov_2026/)
│   └── DC-22248_nov_2026\                    # Matched raw .m4a + verbatim .txt + raw_transcripts.csv
├── organize_and_convert.py                   # ID pairing + python-docx -> verbatim .txt
├── build_manifest.py                         # Rebuild raw_transcripts.csv from raw_audio/ + raw_transcripts/
├── split_dataset.py                          # Silero VAD + faster-whisper anchor splitter (<= 28s, 16 kHz)
├── verify_manifest.py                        # Gate check for flat split_audio/ + manifest.csv
├── verify_dataset.py                         # Gate check for S3 AudioFolder train/validation/test splits
├── qc_dataset.py                             # Dataset QC pipeline (metrics, flags, quarantine, text cleanup)
├── restore.py                                # Restore quarantined pairs from qc_out/quarantine_manifest.json
├── test_qc_dataset.py                        # Unit tests for QC helpers
├── requirements.txt                          # Pinned Python dependencies
└── .venv\                                    # Isolated Python virtual environment
```

## Verification & S3 Upload

```powershell
cd B:\ScribinAi_model
.\.venv\Scripts\Activate.ps1

# 1. Verify S3 AudioFolder splits (1-to-1 WAV/CSV, 16 kHz mono PCM_16, zero source leakage)
python verify_dataset.py --dataset-dir dataset/DC-22248/nov_2026

# 2. Run QC unit tests
python -m unittest test_qc_dataset.py -v

# 3. Upload S3-ready folders using a dedicated AWS profile (never touching default)
aws s3 sync .\dataset s3://<your-bucket>/dataset --profile scribinai
aws s3 sync .\models  s3://<your-bucket>/models  --profile scribinai
aws s3 sync .\outputs s3://<your-bucket>/outputs --profile scribinai
```
