# ScribinAI Medical ASR & Clinical Document Pipeline

HIPAA-conscious, S3-backed clinical speech-to-text (Whisper `large-v3-turbo` DoRA → CTranslate2) and Bedrock-powered note workstation.

> **Data Safety:** All PHI audio, `.docx`, `.txt`, `.csv`, `dataset/`, `models/`, `outputs/`, and `raw_archive/` directories are excluded via `.gitignore`. Only code, requirements, tests, and documentation belong in Git.

---

## Architecture & S3 Layout (`s3://scribinai-dataset-us/`, `us-east-1`)

```text
ScribinAi_model/
├── dataset/                              -> s3://scribinai-dataset-us/dataset/
│   ├── DC-22089/clean_v4/                # 3,238 clips (train 2,561 / val 317 / test 360) — stratified patient-disjoint
│   ├── DC-22248/clean_v4/                #   590 clips (train   436 / val  69 / test  85) — stratified patient-disjoint
│   └── DC-22380/clean_v4/                # 1,726 clips (train 1,276 / val 239 / test 211) — stratified patient-disjoint
├── models/                               -> s3://scribinai-dataset-us/models/
│   ├── ct2/
│   │   ├── GENERAL/                      # Multi-doctor CT2 (G1: int8_float16, beam=5)
│   │   └── DC-22089_v4_dora/             # Dedicated DC-22089 CT2 (S1: int8_float16, beam=3, t=[0,0.2,0.4], rep=1.0)
│   └── adapters/                         # Lightweight DoRA master weights (GENERAL, DC-22089_v4_dora, DC-22248, DC-22380)
├── templates/                            -> s3://scribinai-dataset-us/templates/ (.docx master templates)
├── outputs/                              # QC reports, evaluations, benchmarks, triage, pipeline scorecards, logs
├── AGENTS.md                             # Standing pipeline rules (always use run_training_pipeline.py)
├── run_training_pipeline.py              # Single 8-step end-to-end orchestrator (prep → triage → eval → train → CT2 → bench)
├── rebuild_clean_dataset.py              # Sentence-level chunking, header strip, MD5 dedup, SNR/WER filter, 4-stratum split
├── triage_worst_wer.py                   # Read-only worst-WER clip triage & review-only qc_override_candidates.csv
├── baseline_eval.py                      # Zero-shot & adapter evaluation (requires --final for test/)
├── train_lora.py                         # DoRA/LoRA trainer (0.5-ep eval, patience=3, wer_lexical, dual overfit guard)
├── benchmark_dc22089_asr.py              # Read-only CT2 benchmark (1:1 parity with infer.py decode_overrides)
├── infer.py                              # Unified CT2 / HF inference engine + per-model scribinai_meta.json overrides
├── app.py & static/                      # FastAPI workstation UI (ASR + Smart Review + Template Structuring)
├── pipeline/                             # Stages 2–7 modules (filters, commands, normalize, lexicon, phi_vault,
│                                         #   term_repair, structurer, docx_renderer, templates_registry, english_guard)
├── eval_metrics.py / compare_runs.py     # Lexical/strict WER, CER, med/num/neg/allergy/name/date/punct & speed metrics
└── test_*.py                             # Full pytest suite (227 passed, 1 skipped)
```

---

## Live Production Models & Verified Benchmarks (`NVIDIA A10G`, `us-east-1`)

| Model (`models/ct2/`) | Test Split | Decode Overrides (`scribinai_meta.json`) | WER Raw *(s25)* | CER | Med Acc *(s25)* | Num Acc | Neg Acc | Allergy Flips | Speed |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **`DC-22089_v4_dora`** | `clean_v4/test` (360) | `int8_float16`, `beam=3`, `t=[0,0.2,0.4]`, `rep=1.0`, `p=1.0`, `ng=5` | **`23.77%` *(`23.69%`)*** | `17.67%` | **`76.07%` *(`80.34%`)*** | `83.73%` | `87.76%` | **`0`** | `1.64 s/min` (`36.6×` RT) |
| **`GENERAL`** *(Jessica)* | `DC-22380/clean_v2/test` (174) | `int8_float16`, `beam=5` *(defaults: `t=0.0, rep=1.05`)* | **`9.52%`** | `7.85%` | **`83.74%` *(`85.37%`)*** | `87.43%` | `76.87%` | **`0`** | `1.35 s/min` (`44.4×` RT) |
| **`GENERAL`** *(Applebaum)* | `DC-22248/clean_v2/test` (55) | `int8_float16`, `beam=5` *(defaults: `t=0.0, rep=1.05`)* | **`12.43%`** | `8.87%` | `59.41%` | `65.79%` | **`80.00%`** | **`0`** | `1.11 s/min` (`54.0×` RT) |

- **Zero-leak `DC-22089` check** (`34` truly-unseen clips never in `v2`/`v3`/`v4` train): `DC-22089_v4_dora` (`int8_float16`, `b3`) scored **`15.99%` WER / `13.00%` CER / `95.0%` Num / `0` allergy flips** (beating `GENERAL` `30.61%`, `clean_v2` `35.37%`, and `v3_dora` `17.01%`).
- **Clinical LLM Workstation:**
  - **Smart Review (JSON patch correction, full PHI-redacted transcript):** `us.anthropic.claude-sonnet-5-5` (`min_confidence=0.70` suggest / `0.85` auto-conservative).
  - **Template Formatting:** `us.anthropic.claude-haiku-5-5` (authoritative audio-filename metadata override preserved through `PhiVault`).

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
python3 run_training_pipeline.py --doctor DC-22089 --batch clean_v4 --plan-only

# Full end-to-end run from raw audio/text sources
python3 run_training_pipeline.py --doctor DC-22089 --batch clean_v5 --run-name DC-22089_v5_dora \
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
