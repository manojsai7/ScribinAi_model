# ScribinAI Training, Data Preparation & Production Pipeline Rules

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
   - For pooled multi-doctor datasets (e.g. `GENERAL_v2`, excluding `DC-22089`): deduplicate cross-doctor numeric PIDs with priority `test > validation > train`, and balance with sqrt-weighting (`2.0×` repeat cap, zero dropped speech).
4. **Zero-Shot Baseline Evaluation (`baseline_eval.py` + `triage_worst_wer.py`):**
   - Evaluate base model (`openai/whisper-large-v3-turbo`) on the exact same `validation` split.
5. **DoRA/LoRA Training (`train_lora.py`):**
   - Defaults: `--use-dora --eval-every-epochs 0.5 --patience 3 --select-metric wer_lexical --weight-decay 0.02 --val-loss-rise-patience 2 --max-loss-gap 0.35 --baseline-metrics-json <baseline> --merge`.
   - Dual overfit guard: `StrictOverfitStoppingCallback` halts if `val_loss` rises 2 consecutive evals while `train_loss` drops OR `(val_loss - train_loss) > 0.35` for 2 consecutive evals (post `ep>=2.0`); log `peak_loss_gap` and `stop_reason` in `pipeline_summary.md`.
   - Track `val_WER` vs `train_loss`, flag overfitting strictly after `best_epoch`, restore lowest-val-WER checkpoint.
6. **CTranslate2 Export + Exact-Parity Benchmark + Triage:**
   - Export `models/ct2/<run_name>/`, run `ensure_ct2_alignment_heads()`, verify `11,621` unique `suppress_ids` with `0` duplicates, and apply validated `--decode-overrides-json` only after A/B proof.
   - Benchmark on unseen `test` split with **exact `infer.py` parity** (`suppress_tokens=[]` for fine-tuned local CT2 dirs, `no_speech_threshold=0.75`, `condition_on_previous_text=False`, `vad_filter=False`, plus `compute_type` and `without_timestamps` from `scribinai_meta.json`) via `benchmark_dc22089_asr.py --dc22089-label <run_name>_ct2` and run `triage_worst_wer.py --emit-qc-candidates`.
   - Never assume one `decode_overrides` profile fits all models (see `MODEL_WINNING_CONFIGS.md`): e.g. `GENERAL_v2` uses `int8_bfloat16` + `without_timestamps: true` + `nr=6`, while `DC-22089_v4_dora` MUST stay on `int8_float16` + `without_timestamps: true` + `nr=6` (`int8_bfloat16` and `nr=5` both regress / flip allergies on `DC-22089_v4_dora`).
   - Re-evaluate any Model Soup candidate under the target model's **winning** `decode_overrides` before considering promotion.
7. **Live Safety:**
   - Active production models are **`models/ct2/GENERAL_v2`** (default) and **`models/ct2/DC-22089_v4_dora`**. Never overwrite either without explicit benchmark proof (including `0` clinical allergy-negation regressions), `MODEL_WINNING_CONFIGS.md` update, S3 `scribinai_meta.json` sync, and explicit user confirmation.
8. **Inference, Auto Smart Review & Billing Safety:**
   - Routing defaults: `SCRIBIN_GENERAL_MODEL_ID="GENERAL_v2"`, `SCRIBIN_PINNED_DOCTORS="GENERAL_v2"`, `SCRIBIN_FALLBACK_TO_GENERAL="false"` (no silent fallback unless explicitly enabled). UI sends `allow_base_fallback=false` and flags `ct2_base` as `BASE FALLBACK`.
   - Long audio (`>30s`): cached `BatchedInferencePipeline` (`SCRIBIN_CT2_BATCH_SIZE=8`) skips duplicate VAD; serial fallback runs VAD. Cache `batched_transcribe_params` per `_LoadedBackend`.
   - Confidence & N-best with `without_timestamps: true`: `infer.py` falls back to segment `avg_logprob < -0.55` (`scope: "segment"`) to populate `low_conf_spans` and trigger `_extract_ct2_nbest`.
   - Auto Smart Review: `POST /v1/jobs` defaults to `run_smart_review=True`, `smart_review_mode="apply_patches"` (allows `"suggest"` override). UI forwards `patient_meta` into `PhiVault` and renders an explicit warning for `blocked_residual_phi`. Stage B catches `proofread_transcript` failures so completed Stage A transcripts are preserved with `smart_review_error`.
   - Zero-PHI billing & lifecycle: `pipeline/usage_meter.py` counts normalized `input_tokens`/`output_tokens` (fallback camelCase) and closes all SQLite connections with `contextlib.closing(...)`. `pipeline/job_queue.py` uses `"reviewing"` for Smart Review-only Stage B and supports cancelling in `("transcribing", "reviewing", "structuring")`.
