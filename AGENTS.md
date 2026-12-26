# ScribinAI Training & Data Preparation Rules

Whenever the user asks to **process/prepare data**, **rebuild a dataset**, or **train/evaluate a Whisper model**, ALWAYS run the full pipeline via `run_training_pipeline.py` (never skip a stage):

1. **Data Preparation & Chunking (`--sources ...` → `rebuild_clean_dataset.py`):**
   - Sentence-level chunking, unspoken-header stripping, MD5 dedup, foreign-script filter, SNR/clipping filter.
   - Real per-chunk `jiwer.wer` check → `outputs/qc/<doctor>/<batch>/chunk_wer_report.csv` (hard-drop only extreme alignment mismatches: `WER >= 0.85` AND `length_ratio < 0.45` or `> 2.2`; flag `>= 0.45`).
   - Clinical safety phrases (`NKDA` / `Allergies:` / short `Denies`) are exempt from `max_identical_clips=5` (`max_safety_clips=40`).
   - 4-stratum patient-ID-disjoint 80/10/10 split (`nkda`, `alg_other`, `hdr`, `body`).
   - Check/warn ALL-CAPS labels (opt-in `--normalize-all-caps`).
2. **Post-Chunking Triage (`triage_worst_wer.py`):**
   - Run read-only on `chunk_wer_report.csv` (or `--qc-csv`) with `--emit-qc-candidates` (`rejected=False` by default — never silently drop hard real speech).
3. **Split Isolation & Balance Audit (`audit_dataset_splits`):**
   - Zero `source_file` and zero numeric `patient_id` leaks across `train`/`validation`/`test`.
4. **Zero-Shot Baseline Evaluation (`baseline_eval.py` + `triage_worst_wer.py`):**
   - Evaluate base model (`openai/whisper-large-v3-turbo`) on the exact same `validation` split.
5. **DoRA/LoRA Training (`train_lora.py`):**
   - Defaults: `--use-dora --eval-every-epochs 0.5 --patience 3 --select-metric wer_lexical --weight-decay 0.02 --val-loss-rise-patience 2 --max-loss-gap 0.35 --baseline-metrics-json <baseline> --merge`.
   - Dual overfit guard: `StrictOverfitStoppingCallback` halts if `val_loss` rises 2 consecutive evals while `train_loss` drops OR `(val_loss - train_loss) > 0.35` for 2 consecutive evals (post `ep>=2.0`); log `peak_loss_gap` and `stop_reason` in `pipeline_summary.md`.
   - Track `val_WER` vs `train_loss`, flag overfitting strictly after `best_epoch`, restore lowest-val-WER checkpoint.
6. **CTranslate2 FP16 Export + Benchmark + Triage:**
   - Export `models/ct2/<run_name>/`, run `ensure_ct2_alignment_heads()`, apply validated `--decode-overrides-json` only after A/B proof.
   - Benchmark on unseen `test` split (`benchmark_dc22089_asr.py --dc22089-label <run_name>_ct2`) and run `triage_worst_wer.py --emit-qc-candidates`.
7. **Live Safety:**
   - Never overwrite a live production model (`models/ct2/GENERAL`, `models/ct2/DC-22089_v3_dora`) without explicit benchmark proof & user confirmation.
