# ScribinAI Medical ASR & Clinical Document Pipeline

HIPAA-conscious, S3-backed clinical speech-to-text (Whisper `large-v3-turbo` DoRA → CTranslate2) and Bedrock-powered note workstation.

> **Data Safety:** All PHI audio, `.docx`, `.txt`, `.csv`, `dataset/`, `models/`, `outputs/`, and `raw_archive/` directories are excluded via `.gitignore`. Only code, requirements, tests, and documentation belong in Git.

---

## Architecture & S3 Layout (`s3://<bucket>/`)

```text
ScribinAi_model/
├── dataset/                              -> s3://<bucket>/dataset/
│   └── <DOCTOR_ID>/<batch>/              # Stratified patient-ID-disjoint 80/10/10 AudioFolder (train/validation/test)
├── models/                               -> s3://<bucket>/models/
│   ├── ct2/
│   │   ├── GENERAL_v2/                   # Default multi-doctor CT2 runtime (int8_bfloat16, beam=3, ng=6, no_ts)
│   │   └── <DOCTOR_ID>_v4_dora/          # Dedicated per-doctor CT2 runtime (int8_float16, beam=3, ng=6, no_ts)
│   └── adapters/                         # Lightweight DoRA master weights
├── templates/                            -> s3://<bucket>/templates/ (.docx master templates)
├── outputs/                              # QC reports, evaluations, benchmarks, triage, pipeline scorecards, logs
├── AGENTS.md                             # Standing pipeline & safety rules (always use run_training_pipeline.py)
├── MODEL_WINNING_CONFIGS.md              # Verified Pareto-winning decode_overrides & rejected levers per model
├── run_training_pipeline.py              # Single end-to-end orchestrator (prep → triage → eval → train → CT2 → bench)
├── rebuild_clean_dataset.py              # Sentence-level chunking, header strip, MD5 dedup, SNR/WER filter, 4-stratum split
├── triage_worst_wer.py                   # Read-only worst-WER clip triage & review-only qc_override_candidates.csv
├── baseline_eval.py                      # Zero-shot & adapter evaluation (requires --final for test/)
├── train_lora.py                         # DoRA/LoRA trainer (0.5-ep eval, patience=3, wer_lexical, dual overfit guard)
├── benchmark_dc22089_asr.py              # Read-only CT2 benchmark (1:1 parity with infer.py decode_overrides)
├── infer.py                              # Unified CT2 / HF inference engine + cached batched (>30s) + avg_logprob fallback
├── app.py & static/                      # FastAPI workstation UI (ASR + Auto Smart Review + Template Structuring)
├── pipeline/                             # Stages 2–7 modules (filters, commands, normalize, lexicon, phi_vault,
│                                         #   term_repair, structurer, docx_renderer, job_queue, usage_meter, english_guard)
├── eval_metrics.py / compare_runs.py     # Lexical/strict WER, CER, med/num/neg/allergy/name/date/punct & speed metrics
└── test_*.py                             # pytest suite (133 passed on EC2 core/API/queue/repair/meter suite)
```

---

## Representative Benchmarks (`NVIDIA A10G`, `us-east-1`)

Full per-model winning configurations, long-audio (`>30s`, `batch_size=8`) metrics, and rejected levers are tracked in [MODEL_WINNING_CONFIGS.md](MODEL_WINNING_CONFIGS.md).

| Model Profile | Held-Out Split | Decode Overrides (`scribinai_meta.json`) | WER Lex | CER | Med Acc | Num Acc | Flips | Speed (short / long `b8`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| **`GENERAL_v2`** *(6-doctor pool)* | `clean_v4/test` (725) | `int8_bfloat16`, `beam=3`, `t=[0,0.2,0.4]`, `rep=1.0`, `p=1.0`, `ng=6`, `without_timestamps=true` | **`10.34%`** | **`7.33%`** | **`78.49%`** | `84.66%` | `1`* | `62.2×` / **`128.2×`** RT |
| **Dedicated DoRA** *(complex voice)* | `clean_v4/test` (360) | `int8_float16`, `beam=3`, `t=[0,0.2,0.4]`, `rep=1.0`, `p=1.0`, `ng=6`, `without_timestamps=true` | **`23.08%`** | **`17.23%`** | `73.50%` | **`86.14%`** | **`0`** | `45.7×` / **`115.8×`** RT |

*\*Single `GENERAL_v2` `test/` flag is one clip collapsing the header allergies phrase (`0` flips on `682`-clip `val/`).*

- **Inference & Safety:**
  - `SCRIBIN_GENERAL_MODEL_ID="GENERAL_v2"`, `SCRIBIN_PINNED_DOCTORS="GENERAL_v2"`, `SCRIBIN_FALLBACK_TO_GENERAL="false"` (no silent fallback unless opted in).
  - Long audio (`>30s`) uses cached `BatchedInferencePipeline` (`SCRIBIN_CT2_BATCH_SIZE=8`, skipping duplicate VAD; serial fallback runs VAD).
  - With `without_timestamps=true`, `infer.py` falls back to segment `avg_logprob < -0.55` (`scope: "segment"`) to preserve Smart Review hints and `_extract_ct2_nbest`.
- **Clinical LLM Workstation:**
  - **Auto Smart Review (`run_smart_review=True`, `mode="apply_patches"` by default, `"suggest"` override):** `us.anthropic.claude-sonnet-5-5` (`min_confidence=0.70`, forwards `patient_meta` into `PhiVault`, warns on `blocked_residual_phi`, and preserves Stage A transcripts via `smart_review_error` if Bedrock fails).
  - **Template Formatting:** `us.anthropic.claude-haiku-5-5` (authoritative audio-filename metadata override preserved through `PhiVault`).
  - **Zero-PHI Billing & Lifecycle:** `pipeline/usage_meter.py` logs normalized `input_tokens`/`output_tokens` (closing all SQLite handles cleanly); `pipeline/job_queue.py` supports `"reviewing"` cancellation on `DELETE /v1/jobs/{id}`.

---

## Autonomous Training Pipeline (`AGENTS.md` + `run_training_pipeline.py`)

Always run data preparation, training, export, and benchmarking through `run_training_pipeline.py` so no stage is skipped:

1. **Data Preparation & Chunking (`--sources ...` → `rebuild_clean_dataset.py`):**
   - Sentence-level chunking, unspoken-header stripping, MD5 dedup, foreign-script & SNR/clipping filters.
   - Per-chunk `jiwer.wer` check → `outputs/qc/<doctor>/<batch>/chunk_wer_report.csv` (hard-drops only extreme alignment mismatches: `WER >= 0.85` AND `length_ratio < 0.45` or `> 2.2`).
   - Clinical safety phrases (`NKDA` / `Allergies:` / short `Denies`) exempted from `max_identical_clips=5` (`max_safety_clips=40`).
   - Built-in 4-stratum patient-ID-disjoint 80/10/10 split (`nkda`, `alg_other`, `hdr`, `body`).
2. **Post-Chunking Triage (`triage_worst_wer.py`):** read-only worst-WER report with `--emit-qc-candidates` (`rejected=False`).
3. **Split Isolation & Balance Audit (`audit_dataset_splits`):** enforces zero `source_file` and zero numeric `patient_id` leaks.
4. **Zero-Shot Baseline (`baseline_eval.py`):** evaluates `openai/whisper-large-v3-turbo` on the exact same `validation` split.
5. **DoRA Training (`train_lora.py`):** defaults `--use-dora --eval-every-epochs 0.5 --patience 3 --select-metric wer_lexical --weight-decay 0.02 --val-loss-rise-patience 2 --max-loss-gap 0.35 --merge`. Dual overfit guard halts if `val_loss` rises 2 consecutive evals while `train_loss` falls OR `(val_loss - train_loss) > 0.35` for 2 consecutive evals (post `ep >= 2.0`).
6. **CTranslate2 FP16 Export + Benchmark + Triage:** exports `models/ct2/<run_name>/`, calls `ensure_ct2_alignment_heads()`, benchmarks on unseen `test` split (1:1 parity with `infer.py` `decode_overrides`), and writes `outputs/pipelines/<run_name>/pipeline_summary.{json,md}`.

```bash
# Audit & preview exact commands (no GPU usage)
python3 run_training_pipeline.py --doctor <DOCTOR_ID> --batch <batch> --plan-only

# Full end-to-end run from raw audio/text sources
python3 run_training_pipeline.py --doctor <DOCTOR_ID> --batch <batch> --run-name <run_name> \
  --sources /path/to/raw_audio_and_docs --device cuda
```

---

## Cost Reference (`us-east-1`, On-Demand)

- **EC2 `g5.xlarge` (`A10G` 24 GB) + `100 GB gp3` EBS:**
  - Running: **`$1.006/hr`** compute (`~$185/mo` at 8 hr/day, `~$742/mo` 24/7).
  - Stopped: **`$0.00/hr`** compute + **`$8.00/mo`** EBS (`~$0.011/hr`).
- **S3 Standard (`~10 GB` clean):** **`~$0.20–$0.25/mo`** (`$0.023/GB-mo`).
- **Full DoRA Training (incl. GPU alignment/chunking):** `3 hrs` data **`~$1.37–$1.90/run`** · `5 hrs` data **`~$2.27–$2.90/run`**.
- **Bedrock (`us.anthropic.*`):** Sonnet 5.5 Smart Review **`~$0.010–$0.016/note`** · Haiku 5.5 Template Formatting **`~$0.0015–$0.0026/note`**.
- **Auto-stop after long runs:** `bash train.sh && sudo shutdown -h now` (or a CloudWatch idle alarm) keeps you from paying for overnight idle GPU hours.
