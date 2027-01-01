# ScribinAI Medical ASR & Clinical Document Pipeline

HIPAA-conscious, S3-backed clinical speech-to-text (Whisper `large-v3-turbo` DoRA → CTranslate2) and AWS Bedrock-powered structured note engine.

> **Data Safety:** All PHI audio, `.docx`, `.txt`, `.csv`, `dataset/`, `models/`, `outputs/`, `generated_docs/`, `prior_docs/`, `tenant_templates/`, `.env`, API key files, and `raw_archive/` directories are excluded via `.gitignore`. Only code, non-PHI lexicon/config templates, requirements, tests, and documentation belong in Git.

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
├── lexicon/
│   └── medical_lexicon.json              # Curated medical spelling lexicon (6,706 single terms / 1,595 multi-word phrases)
├── deploy/
│   ├── scribin-api.service               # systemd unit (VPC-private deployment behind ALB/TLS)
│   └── STAGE3_PROD_RUNBOOK.md            # Production hardening, durable metering & networking runbook
├── scripts/
│   ├── create_api_key.py                 # Generates hashed per-client API key records
│   ├── load_test_jobs.py                 # Concurrent /v1/jobs load-test harness
│   └── pentest_smoke_check.py            # Verifies 401/403/404/429 & zero-PHI audit invariants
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
├── app.py & static/                      # FastAPI API server + local workstation UI
├── pipeline/                             # Production pipeline modules:
│                                         #   filters, commands, normalize, lexicon, english_guard,
│                                         #   phi_vault, term_repair, prior_docs, structurer, validator,
│                                         #   templates_registry, docx_renderer, job_queue, api_auth,
│                                         #   webhook, usage_meter, audio_probe
├── eval_metrics.py / compare_runs.py     # Lexical/strict WER, CER, med/num/neg/allergy/name/date/punct & speed metrics
└── test_*.py                             # pytest unit & integration suite
```

---

## End-to-End Inference Pipeline

```text
Audio (upload or S3 object)
  └─▶ Stage A: Local Whisper CT2 (GENERAL_v2 / dedicated DoRA, never leaves VPC)
        └─▶ Stages 2–5: Post-processing (filters, spoken commands, dates, medical lexicon)
              └─▶ PhiVault #1 (18-identifier redaction + residual-PHI fail-closed gate)
                    └─▶ Stage B1: Auto Smart Review (us.anthropic.claude-sonnet-5-5, local patch apply + purge)
                          └─▶ PhiVault #2 (+ prior docs, flags, low_conf spans + residual-PHI gate)
                                └─▶ Stage B2: Clinical Structuring (us.anthropic.claude-haiku-5-5, repair pass w/ gate)
                                      └─▶ Local Rehydrate + Purge → Clinical Validator → .docx / .txt render
```

- **Inference & Routing Defaults:**
  - `SCRIBIN_GENERAL_MODEL_ID="GENERAL_v2"`, `SCRIBIN_PINNED_DOCTORS="GENERAL_v2"`, `SCRIBIN_FALLBACK_TO_GENERAL="false"` (no silent fallback unless opted in).
  - Long audio (`>30s`) uses cached `BatchedInferencePipeline` (`SCRIBIN_CT2_BATCH_SIZE=8`, skipping duplicate VAD; serial fallback runs VAD).
  - With `without_timestamps=true`, `infer.py` falls back to segment `avg_logprob < -0.55` (`scope: "segment"`) to preserve Smart Review hints and `_extract_ct2_nbest`.
  - Stage A `filename_meta` is merged with caller-supplied `patient_meta` (explicit caller fields win) and ISO dates are normalized to `MM/DD/YYYY`.
- **Smart Review & Structuring:**
  - **Auto Smart Review (`run_smart_review=True`, `mode="apply_patches"` default, `"suggest"` override):** `us.anthropic.claude-sonnet-5-5` (`min_confidence=0.70`). Preserves Stage A transcript with `smart_review_error` if Bedrock fails; skips Stage B2 (`document_error="blocked_residual_phi"`) if Stage B1 blocks residual PHI.
  - **Template Formatting:** `us.anthropic.claude-haiku-5-5` (`DEFAULT_BEDROCK_MODEL`) supporting built-in and per-tenant/per-doctor custom `.docx` templates (including `template_s3_key` sync).
- **Async API Endpoints:**
  - `POST /v1/jobs` (multipart upload or JSON `s3_key` + optional `template_s3_key` + HTTPS `webhook_url`, returns `202`)
  - `GET /v1/jobs/{job_id}` (stage-accurate `progress_pct`, `stage_label`, `eta_sec`)
  - `GET /v1/jobs/{job_id}/events` (SSE stream) · `GET /v1/jobs/{job_id}/result` · `DELETE /v1/jobs/{job_id}` (cancels `queued`/`transcribing`/`reviewing`/`structuring` and immediately removes generated `.docx`/`.txt`)
  - `GET /api/templates` · `POST /api/templates/upload` · `GET /api/download/{doc_id}?fmt=docx|txt` · `GET /v1/jobs/metrics` · `GET /api/health`
  - **Durable Zero-PHI Billing (`pipeline/usage_meter.py`):** pluggable `SQLiteUsageMeter` (dev default), `DynamoDBUsageMeter`, and `PostgresUsageMeter` with per-model token splitting (Smart Review vs Structuring).

---

## Representative Benchmarks (`NVIDIA A10G`, `g5.xlarge`, `us-east-1`)

Full per-model winning configurations, long-audio (`>30s`, `batch_size=8`) metrics, and rejected levers are tracked in [MODEL_WINNING_CONFIGS.md](MODEL_WINNING_CONFIGS.md).

| Model Profile | Held-Out Split | Decode Overrides (`scribinai_meta.json`) | WER Lex | CER | Med Acc | Num Acc | Flips | Speed (short / long `b8`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| **`GENERAL_v2`** *(6-doctor pool)* | `clean_v4/test` (725) | `int8_bfloat16`, `beam=3`, `t=[0,0.2,0.4]`, `rep=1.0`, `p=1.0`, `ng=6`, `without_timestamps=true` | **`10.34%`** | **`7.33%`** | **`78.49%`** | `84.66%` | `1`* | `62.2×` / **`128.2×`** RT |
| **Dedicated DoRA** *(complex voice)* | `clean_v4/test` (360) | `int8_float16`, `beam=3`, `t=[0,0.2,0.4]`, `rep=1.0`, `p=1.0`, `ng=6`, `without_timestamps=true` | **`23.08%`** | **`17.23%`** | `73.50%` | **`86.14%`** | **`0`** | `45.7×` / **`115.8×`** RT |

*\*Single `GENERAL_v2` `test/` flag is one clip collapsing the header allergies phrase (`0` flips on `682`-clip `val/`).*

---

## Security, Privacy & AWS Bedrock Safeguards

### Implemented Controls in Code
- **Local `PhiVault` (`pipeline/phi_vault.py`):** session-scoped HIPAA Safe Harbor (18-identifier) regex + header + clinical-allowlist redactor with optional local Presidio NER hook (`SCRIBIN_PHI_USE_PRESIDIO=true`). Fixed placeholders (`[PATIENT_NAME]`, `[PATIENT_SURNAME]`, `[RECORD_ID]`, `[DOB]`, `[DOI]`, `[VISIT_DATE]`) and numbered placeholders (`[PERSON_1]`, `[DATE_1]`, `[PHONE_1]`, `[SSN_1]`, `[EMAIL_1]`, `[ADDRESS_1]`, `[LOC_1]`, `[ORG_1]`, `[ZIP_1]`, `[ID_1]`, `[URL_1]`, `[IP_1]`, `[FAX_1]`, `[AGE_90_PLUS_1]`, `[BIOMETRIC_1]`). Sessions are purged immediately in `finally:` blocks after each stage (with TTL expiration fallback).
- **Fail-Closed Residual-PHI Gate:** `detect_residual_phi()` scans redacted transcripts, prior docs, `low_conf_spans`, `asr_review_flags`, and Stage B2 repair-pass payloads for remaining `EMAIL`, `SSN`, `PHONE`, `FAX`, `URL`, `IPv4`, and `MRN` patterns before calling Bedrock.
- **US-Only Bedrock Routing (`pipeline/structurer.py`):** single `_invoke_bedrock()` entry point enforcing `SCRIBIN_ALLOWED_BEDROCK_REGIONS` (default `us-east-1,us-west-2,us-gov-west-1`), blocking `global.*` cross-region profiles unless explicitly overridden, and requiring `https://` endpoint URLs.
- **Zero-PHI Observability:** `PhiAuditLogger` (`outputs/logs/phi_audit.jsonl`) strips forbidden keys and logs only event names, session IDs, category counts, and allowlisted metadata. Webhooks and `usage_meter` contain zero patient text or identifiers.
- **Auth & Tenant Isolation (`pipeline/api_auth.py`):** constant-time SHA-256 verification (`hmac.compare_digest`), per-client sliding-window rate limiting, wildcard CORS `*` blocked when auth is enabled, `SCRIBIN_FAKE_*` blocked in prod when auth is enabled, and strict `tenants/<tenant_slug>/...` S3 key validation rejecting traversal/query/control characters.
- **Outbound Webhook Hardening (`pipeline/webhook.py`):** HTTPS-only (unless localhost explicitly enabled for dev), optional `SCRIBIN_WEBHOOK_ALLOWED_HOSTS` allowlist, SSRF private/loopback/metadata IP blocking, pre-connect DNS re-validation, `_NoRedirectHandler` blocking `3xx` redirects, and `t=<ts>,v1=<hmac_sha256>` payload signing.
- **Document & Upload Safety:** streaming 1 MB temp-file upload caps, `.docx` zip-bomb guard (`250` entries, `64 MB` uncompressed, `100×` compression ratio), XML scrubbing of comments/hidden runs/stale dates, prompt-injection sanitization of placeholder format hints, explicit `ServerSideEncryption` (`aws:kms` or `AES256`) on S3 template uploads, and security headers (`nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`, optional HSTS).

### Production Deployment Checklist
- Execute the **AWS Business Associate Addendum (BAA)** in AWS Artifact and keep **Bedrock Model Invocation Logging OFF** (AWS Bedrock does not train base models on customer prompts/outputs).
- Treat Bedrock as HIPAA-covered under the BAA (regex-only redaction cannot guarantee 100% recall on unanchored bare names); optionally evaluate local Presidio NER (`SCRIBIN_PHI_USE_PRESIDIO=true`).
- Terminate TLS 1.2+ at an ALB/reverse proxy, restrict instance port `8000` to VPC/ALB security groups only, use an EC2 IAM Role (no static AWS keys), enforce IMDSv2, enable KMS encryption on EBS/S3, and configure VPC PrivateLink endpoints for `bedrock-runtime`, `s3`, and Secrets Manager.
- Required production environment flags:
  - `SCRIBIN_REQUIRE_API_KEY=true` + `SCRIBIN_API_KEYS_FILE` (or Secrets Manager)
  - `SCRIBIN_AWS_BAA_CONFIRMED=true`
  - `SCRIBIN_ALLOWED_BEDROCK_REGIONS=us-east-1,us-west-2,us-gov-west-1`
  - `SCRIBIN_ALLOW_GLOBAL_BEDROCK=false`
  - `SCRIBIN_WEBHOOK_ALLOWED_HOSTS=<your-backend-host>` + `SCRIBIN_ALLOW_LOCALHOST_WEBHOOK=false` + `SCRIBIN_WEBHOOK_SECRET=<random-secret>`
  - `SCRIBIN_ENABLE_HSTS=true`, `SCRIBIN_ARTIFACT_TTL_MIN=15`, `SCRIBIN_MAX_AUDIO_UPLOAD_MB=50` (or appropriate cap)
  - Restrict `.env`, `outputs/logs/`, and `usage_meter.sqlite3` permissions (`0600`/`0700`); configure S3 lifecycle expiry for **all** tenant audio prefixes (e.g., `tenants/`).
- See [deploy/STAGE3_PROD_RUNBOOK.md](deploy/STAGE3_PROD_RUNBOOK.md) for `systemd` setup, durable metering, and verification commands.

---

## Autonomous Training Pipeline (`AGENTS.md` + `run_training_pipeline.py`)

Always run data preparation, training, export, and benchmarking through `run_training_pipeline.py` so no stage is skipped:

1. **Data Preparation & Chunking (`--sources ...` → `rebuild_clean_dataset.py`):**
   - Sentence-level chunking, unspoken-header stripping, MD5 dedup, foreign-script & SNR/clipping filters.
   - Per-chunk `jiwer.wer` check → `outputs/qc/<doctor>/<batch>/chunk_wer_report.csv` (hard-drops only extreme alignment mismatches: `WER >= 0.85` AND `length_ratio < 0.45` or `> 2.2`).
   - Clinical safety phrases (`NKDA` / `Allergies:` / short `Denies`) exempted from `max_identical_clips=5` (`max_safety_clips=40`).
   - Built-in 4-stratum patient-ID-disjoint 80/10/10 split (`nkda`, `alg_other`, `hdr`, `body`).
2. **Post-Chunking Triage (`triage_worst_wer.py`):** read-only worst-WER report with `--emit-qc-candidates` (`rejected=False`).
3. **Split Isolation & Balance Audit (`audit_dataset_splits`):** enforces zero `source_file` and zero numeric `patient_id` leaks (cross-doctor numeric PID dedup + sqrt-weighting capped at `2.0×` for pooled multi-doctor builds).
4. **Zero-Shot Baseline (`baseline_eval.py`):** evaluates `openai/whisper-large-v3-turbo` on the exact same `validation` split.
5. **DoRA Training (`train_lora.py`):** defaults `--use-dora --eval-every-epochs 0.5 --patience 3 --select-metric wer_lexical --weight-decay 0.02 --val-loss-rise-patience 2 --max-loss-gap 0.35 --merge`. Dual overfit guard halts if `val_loss` rises 2 consecutive evals while `train_loss` falls OR `(val_loss - train_loss) > 0.35` for 2 consecutive evals (post `ep >= 2.0`).
6. **CTranslate2 Export + Exact-Parity Benchmark + Triage:** exports `models/ct2/<run_name>/`, calls `ensure_ct2_alignment_heads()`, benchmarks on unseen `test` split (1:1 parity with `infer.py` `decode_overrides`), and writes `outputs/pipelines/<run_name>/pipeline_summary.{json,md}`.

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
- **Auto-stop after long runs:** `bash train.sh && sudo shutdown -h now` (or a CloudWatch idle alarm) prevents paying for overnight idle GPU hours.
