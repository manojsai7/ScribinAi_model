# ScribinAI Clinical Transcription & Documentation API — Integration Guide

> **Audience:** US clinics, hospitals, EHR vendors, and healthcare engineering teams integrating ScribinAI into their own backend and UI.  
> **API Version:** `2.0.0` (Server-to-Server REST + Async Webhooks / SSE)  
> **Document Status:** Production Integration Reference *(convert this Markdown file directly to PDF for external distribution)*

---

## 1. What Is ScribinAI? (Plain-English Overview)

**ScribinAI** is a HIPAA-ready, GPU-accelerated medical speech-to-text and clinical documentation API built for US clinics and hospitals. You connect it directly to your **existing website, EHR, or dictation app** so doctors record or upload patient visits and automatically receive formatted **`.docx` medical notes** — including:

- **Follow-Up Notes**
- **New Patient Evaluations**
- **Telephone / Telehealth Encounter Notes**
- **Surgical / Procedure Consults & Any Custom Clinic `.docx` Template**

> **New to APIs? Read this 30-second summary:**  
> Think of ScribinAI as a **private, ultra-fast medical transcription team inside AWS**.  
> 1. Your doctor records audio in **your** website.  
> 2. Your server drops the audio into a **locked private folder (S3)** and sends ScribinAI a small ticket (`POST /v1/jobs`).  
> 3. ScribinAI transcribes the audio, fixes medical spelling, fills your clinic's `.docx` template, and **pings your server back** with the finished document.  
> 4. Your website displays the note for the doctor to review and sign off — and ScribinAI **deletes its temporary copy**.

### Plain-English Glossary (For Non-Technical Teams)

| Term | What It Means in Simple Words |
| --- | --- |
| **API Key (`sk_live_…`)** | Your clinic's private password so only *your* server can call ScribinAI. Never share it in browser code. |
| **Tenant (`tenant_slug`)** | Your clinic's strictly locked private workspace/folder inside ScribinAI. Other clinics can never see your files. |
| **Presigned S3 URL** | A temporary, single-use upload link (valid for a few minutes) so large audio files go straight to encrypted cloud storage safely. |
| **Webhook** | An automatic "your file is ready!" phone call from ScribinAI to your server so your app doesn't have to keep asking. |
| **HMAC Signature** | A tamper-proof digital stamp on every webhook so your server knows for sure the message genuinely came from ScribinAI. |
| **RPM (Requests/Min)** | How many API calls per minute your key can make (prevents accidental spam; default `60/min`, raisable anytime). |

### How the Pipeline Works

Every audio job flows through a decoupled **two-stage clinical pipeline**:

1. **Stage A — Fine-Tuned Clinical Speech-to-Text (GPU)**
   - Powered by **`GENERAL_v2`**, a fine-tuned Whisper Large-v3-Turbo model served on CTranslate2 (`int8_bfloat16`, `beam_size=3`, batched long-audio decoding).
   - Optionally uses a **custom-trained clinic or doctor specialist model** (see Section 1.1 below) when authorized on your API key.
   - Outputs verbatim clinical text, filename-parsed encounter metadata (when present), and low-confidence segment flags.
   - Temporary staged audio is **deleted immediately** after Stage A finishes and before Stage B begins.
2. **Stage B1 — Clinical Proofreading & Medical Term Auto-Patching**
   - Powered by **Claude Sonnet 5.5** on AWS Bedrock.
   - Redacted locally by **`PhiVault`** before any LLM call; repairs medical terminology and dictation errors in `"apply_patches"` (default) or `"suggest"` (review-only) mode.
   - Preserves Stage A output safely (`smart_review_error`) if the LLM call ever fails or is blocked by residual PHI checks.
3. **Stage B2 — Structured Template Filling & `.docx` Rendering**
   - Powered by **Claude Haiku 5.5** on AWS Bedrock.
   - Structures the cleaned clinical note into your chosen built-in or clinic-uploaded `.docx` template, merges `patient_meta` (US `MM/DD/YYYY` date normalization), validates output quality, and renders a formatted **`.docx`** (and `.txt`) file.

### 1.1 Optional Custom Clinic & Doctor AI Model Training

Every clinic starts working **immediately on Day 1** with **`GENERAL_v2`** (trained across diverse US clinical dictations) — **no training wait required**.

If your clinic or hospital wants even higher accuracy for a specific doctor's accent, specialty vocabulary (e.g., Orthopedics, Spine, Cardiology, ENT, Neurology), or preferred phrasing:

1. **Provide Past De-Identified/BAA-Covered Samples:** Share historical doctor audio recordings paired with their finalized/corrected notes (under an executed BAA in encrypted S3).
2. **Private Specialist Adapter Training:** ScribinAI trains a **dedicated, isolated LoRA/DoRA adapter** specifically for that doctor or clinic — strictly evaluated on held-out test audio for medical term accuracy, numbers, punctuation, and **zero clinical allergy-negation regressions**.
3. **Plug-and-Play Integration (Zero Code Changes):** Once approved, we authorize the new `model_id` on your clinic's API key. Your website automatically routes that doctor's recordings to their custom model (or passes `"model_id"` in `POST /v1/jobs`) — **no frontend or backend rewrite required**.
4. **Strict Data Isolation:** Custom adapters are private to the owning clinic and are **never shared** with other customers.

### Verified Performance Benchmarks (`GENERAL_v2`, Unseen Clinical Test Split)

Evaluated on an NVIDIA A10G (`ctranslate2 4.9.3`, `faster-whisper 1.2.1`, held-out patient-ID-disjoint clinical test set of `725` clips / `137.55` audio minutes):

| Metric | Value |
| --- | --- |
| **Lexical WER** | **`10.34%`** *(down from `12.00%` baseline)* |
| **Character Error Rate (CER)** | **`7.33%`** *(down from `9.52%`)* |
| **Medical Term Accuracy** | **`78.76%`** *(up from `76.08%`)* |
| **Punctuation F1** | **`93.45%`** |
| **Short-Clip Latency (`p50` / `p95`)** | **`0.172s` / `0.272s`** |
| **Throughput (Serial / Batched `>30s` Audio)** | **`62.3×` real-time / `128.2×` real-time** (`batch_size=8`) |

> **Clinical note:** ScribinAI produces AI-assisted draft documentation designed for clinician review and sign-off inside your EHR workflow. It is not an autonomous medical device or clinical decision system.

---

## 2. HIPAA Compliance, Security & Privacy Architecture

ScribinAI is engineered for **zero-PHI operational logging** and **strict multi-tenant isolation**:

| Security Control | Implementation Details |
| --- | --- |
| **Local PHI Redaction (`PhiVault`)** | Sensitive identifiers are tokenized locally *before* any AWS Bedrock call and rehydrated locally afterward. |
| **Fail-Closed Residual PHI Guard** | Regex scanning checks redacted payloads for unredacted `SSN`, `PHONE`, `EMAIL`, `FAX`, `MRN`, `URL`, `IPv4`, and `IPv6`. If any identifier remains, **Bedrock is NOT called** and the job flags `blocked_residual_phi` (audit event `BEDROCK_BLOCKED_PHI`). *(Optional local Presidio NER hook available when enabled by deployment.)* |
| **Zero-PHI Logs, Status & Webhooks** | Job status responses, webhooks, API audit logs, and usage metering records **never** include patient names, transcripts, filenames, local audio paths, or API keys. |
| **Strict Tenant Isolation** | Every API key derives a unique immutable `tenant_slug` (`<client_id>_<8-hex-sha256>`). All S3 audio/template prefixes, generated `.docx` directories, prior-doc stores, and job lookups are scoped to `tenant_slug`. Cross-tenant access returns HTTP **`404`**. |
| **API Key Security** | Keys are 256-bit random tokens (`sk_live_<64-hex>`). Only SHA-256 digests are stored server-side. Verification uses constant-time `hmac.compare_digest` with no early exit. Optional per-key `allowed_doctors` (model allowlist) and `rate_limit_rpm` sliding-window enforcement. |
| **Short Retention & Artifact Purge** | Staged audio is unlinked immediately after Stage A. Generated `.docx`/`.txt` files, prior-doc indices, and completed in-memory job payloads auto-purge after `SCRIBIN_ARTIFACT_TTL_MIN` (default **`15` minutes**, swept every `5` minutes). Use `DELETE /v1/jobs/{job_id}` to purge immediately after storing your copy. |
| **Template & Prior-Doc Safety** | Uploaded `.docx` templates and prior docs pass archive validation & metadata scrubbing (`scrub_docx_template_bytes`) to block malformed archives and zip bombs. |
| **Webhook SSRF & Replay Defense** | Webhooks require `HTTPS`, validate URLs both at submit time and immediately before connect (blocking private/loopback/link-local/reserved IPs to defeat DNS rebinding), block all HTTP `3xx` redirects, support exact host allowlists, and sign payloads with HMAC-SHA256 + timestamp replay window (`300s`). |
| **HTTP Security Headers** | Responses enforce `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`, `Cache-Control: no-store` on `/api/*` and `/v1/*`, and `Strict-Transport-Security` when `SCRIBIN_ENABLE_HSTS=true` behind TLS. |

### Shared-Responsibility Requirements for Clinic Go-Live

Before processing real Protected Health Information (PHI):
1. **Executed AWS BAA:** Ensure a signed Business Associate Addendum is active in AWS Artifact (and between your organization and ScribinAI). ScribinAI refuses to start in authenticated mode unless `SCRIBIN_AWS_BAA_CONFIRMED=true`.
2. **Server-to-Server Only:** **Never** embed ScribinAI API keys in browser JavaScript, mobile apps, or client-side code. Always call ScribinAI from your secured backend over **HTTPS (TLS 1.2+)**.
3. **Do Not Use Browser Speech-to-Text for PHI:** Keep live dictation audio strictly client-side (e.g., local PCM/WAV recording) and upload directly to encrypted S3 under your tenant prefix.
4. **Encryption at Rest:** Store audio/templates in the dedicated encrypted S3 bucket (`AES-256` or customer-managed `SSE-KMS`) with short lifecycle expiration on audio objects.

---

## 3. Recommended Integration Architecture

Always integrate using **Direct-to-S3 Presigned Uploads + Async `POST /v1/jobs` (JSON) + Signed Webhooks**:

```mermaid
sequenceDiagram
    participant UI as Clinic Frontend / EHR UI
    participant BE as Clinic Backend
    participant S3 as Encrypted Tenant S3 Bucket
    participant AI as ScribinAI API (GPU + Bedrock)

    UI->>BE: 1. Request upload URL (authenticated user)
    BE->>S3: Generate short-lived Presigned PUT URL<br/>(tenants/{tenant_slug}/audio/...)
    BE-->>UI: Return presigned PUT URL
    UI->>S3: 2. Upload audio directly to S3
    UI->>BE: 3. Confirm upload + encounter metadata + template
    BE->>AI: 4. POST /v1/jobs (JSON with s3_key & webhook_url)
    AI-->>BE: 202 Accepted (job_id, status_url, result_url)
    Note over AI: Stage A: Whisper CT2 (audio deleted right after)<br/>Stage B1: PhiVault + Sonnet 5.5 repair<br/>Stage B2: PhiVault + Haiku 5.5 .docx fill
    AI->>BE: 5. POST webhook (HMAC-SHA256 signed, zero PHI)
    BE->>AI: 6. GET /v1/jobs/{job_id}/result
    BE->>AI: 7. GET /api/download/{doc_id}?fmt=docx
    BE->>BE: Save .docx into clinic EHR / storage
    BE->>AI: 8. DELETE /v1/jobs/{job_id} (immediate PHI purge)
    BE-->>UI: Show completed note for clinician review
```

### Why This Pattern Matters
- **No timeouts:** Web servers never hold open HTTP connections while long recordings transcribe.
- **No backend bottlenecks:** Large 20–50 MB recordings upload directly from browsers to S3 (`3–5` concurrent uploads recommended for clinic bulk batches).
- **Zero UI coupling:** All patient/encounter records remain in *your* database. ScribinAI acts as a stateless, zero-PHI-at-rest transcription engine.

---

## 4. Authentication & Key Management

Pass your API key on every protected endpoint using either header (never in query strings):

```http
Authorization: Bearer sk_live_<your_64_hex_key>
```
or
```http
X-API-Key: sk_live_<your_64_hex_key>
```

- **Key issuance:** Each clinic receives a unique `sk_live_...` token (shown **once** at provisioning) paired with an isolated `tenant_slug` (`<client_id>_<8-hex>`), optional model allowlist (`allowed_doctors`), and per-minute rate limit (`rate_limit_rpm`, default **`60` req/min**; HTTP `429` includes `Retry-After`).
- **Rotation & revocation:** Keys stored via `SCRIBIN_API_KEYS_FILE` are reloaded on every request, enabling **zero-downtime rotation** (two active keys briefly) and **instant revocation** (`401 Invalid or revoked API key.`).
- **Webhook secret:** A separate high-entropy `SCRIBIN_WEBHOOK_SECRET` is issued for verifying inbound webhook signatures.

---

## 5. Complete API Reference

Base URL: `https://<your-assigned-scribinai-host>` *(all production traffic must use HTTPS)*

### Supported File Formats & Limits

| Type | Allowed Extensions | Default Max Size |
| --- | --- | --- |
| **Audio** | `.wav`, `.m4a`, `.mp3`, `.ogg`, `.flac`, `.webm`, `.mp4`, `.dss` | **`50 MB`** *(configurable via `SCRIBIN_MAX_AUDIO_UPLOAD_MB`)* |
| **Templates (custom)** | `.docx` only *(legacy `.doc` rejected)* | **`10 MB`** *(configurable via `SCRIBIN_MAX_DOC_UPLOAD_MB`)* |
| **Prior Documents** | `.docx`, `.txt` | **`10 MB`** *(configurable via `SCRIBIN_MAX_DOC_UPLOAD_MB`)* |

> **Unsupported format note:** Proprietary encrypted **`.ds2`** (Olympus DSS Pro) files are rejected with HTTP **`400`**. Ask clinicians to export to `.wav`, `.m4a`, or `.dss` via Olympus ODMS or Express Scribe first.

---

### 5.1 Health Check — `GET /api/health` *(Public)*

Used for uptime monitoring and showing live AI availability inside your portal (cache for `15–30s` on your backend rather than polling per browser tab).

**Response (`200 OK`):**
```json
{ "status": "ok" }
```

---

### 5.2 Submit Async Transcription Job — `POST /v1/jobs` *(Recommended: JSON S3 Mode)*

Enqueues a two-stage job (Stage A transcription + optional Stage B1 proofreading & Stage B2 `.docx` generation).

**Request Body (`application/json`):**

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `s3_key` | string | **required** | Must start with `tenants/<your_tenant_slug>/audio/` (no `..`, `\`, `?`, `#`). |
| `doctor_id` | string | `"GENERAL_v2"` | Clinician/model routing identifier. Must be allowed on your API key. |
| `model_id` | string | `""` | Optional explicit model override (defaults to `doctor_id`). Checked against key allowlist. |
| `filename` | string | `""` | Original audio filename (used for format check + optional encounter metadata parsing). |
| `duration_sec` | number | `null` | Optional audio duration in seconds (improves lane routing and ETA accuracy). |
| `priority` | string | `"auto"` | `"auto"`, `"fast"`, `"long"`, or `"bulk"`. |
| `lane` | string | `null` | Optional explicit override: `"fast"`, `"long"`, or `"bulk"`. |
| `decode_mode` | string | `"accurate"` | `"accurate"` (recommended), `"balanced"`, or `"fast"`. |
| `template_id` | string | `""` | Built-in or uploaded template ID (from `GET /api/templates`). |
| `template_s3_key` | string | `""` | Optional custom `.docx` template at `tenants/<your_tenant_slug>/templates/...docx`. |
| `run_smart_review` | boolean | `true` | Runs Stage B1 clinical term repair via Claude Sonnet 5.5. |
| `smart_review_mode` | string | `"apply_patches"` | `"apply_patches"` (auto-apply safe patches) or `"suggest"` (return suggestions only). |
| `apply_template_defaults` | boolean | `true` | Fills template default labels when dictation omits a section. |
| `allow_base_fallback` | boolean | `false` | Keep `false` in production (prevents silent fallback to base Whisper). |
| `apply_postprocess` | boolean | `true` | Applies clinical postprocessing rules. |
| `rewrite_commands` | boolean | `true` | Rewrites spoken punctuation/formatting commands (e.g., "new paragraph"). |
| `normalize_dates` | boolean | `true` | Normalizes spoken dates. |
| `apply_lexicon` | boolean | `true` | Applies clinical spelling/term lexicon. |
| `patient_meta` | object | `{}` | Optional structured encounter fields (e.g., `patient_name`, `dob`, `doi`, `visit_date`, `chart_number`). ISO dates normalize to US `MM/DD/YYYY`. |
| `webhook_url` | string | `null` | HTTPS callback URL for `job.done` / `job.failed` notifications. |
| `client_job_ref` | string | `""` | Your internal opaque job/encounter ID (echoed back in webhook & status — **do NOT put PHI here**). |
| `batch_id` | string | `""` | Optional opaque batch ID for bulk uploads (no PHI). |

**Priority Lanes & Fair Scheduling:**
- `fast`: audio `<= 300s` (or `<= 5 MB` when duration is unknown) — prioritized `4:1` over `long`.
- `long`: audio `> 300s` (or `> 5 MB`).
- `bulk`: batch/backfill uploads — live (`fast`/`long`) jobs are prioritized `4:1` over `bulk` so background backfills never starve live clinic encounters.
- Within every lane, ScribinAI enforces per-`(tenant_slug, doctor_id)` round-robin **Weighted Fair Queueing (WFQ)**.

**Response (`202 Accepted`):**
```json
{
  "job_id": "job_9f4c2a1b8e7d",
  "status": "queued",
  "lane": "fast",
  "lane_reason": "duration<=300s",
  "duration_sec": 182.4,
  "doctor_id": "GENERAL_v2",
  "model_id": "GENERAL_v2",
  "queue_position": 1,
  "status_url": "/v1/jobs/job_9f4c2a1b8e7d",
  "events_url": "/v1/jobs/job_9f4c2a1b8e7d/events",
  "result_url": "/v1/jobs/job_9f4c2a1b8e7d/result"
}
```

> **Note on Multipart Upload Mode:** `POST /v1/jobs` also accepts `multipart/form-data` (`file` + form fields) for small quick tests, but **does not support `webhook_url`, `client_job_ref`, `batch_id`, `model_id`, or `lane="bulk"`**. Always use **JSON S3 mode** for production clinic integrations.

---

### 5.3 Poll Job Status — `GET /v1/jobs/{job_id}`

Returns strictly zero-PHI progress telemetry:

| `stage` / `status` | `stage_label` | `progress_pct` | Meaning |
| --- | --- | --- | --- |
| `queued` | `"Queued (#N)"` | `5` | Waiting in fair lane |
| `transcribing` | `"Transcribing audio…"` | `10–62` | Stage A GPU Whisper CT2 running |
| `reviewing` | `"Medical term review…"` | `68–80` | Stage B1 Sonnet 5.5 auto-patching |
| `structuring` | `"Building .docx note…"` | `74–94` | Stage B2 Haiku 5.5 template fill |
| `done` | `"Complete"` | `100` | Ready to fetch `/result` & download `.docx` |
| `failed` | `"Failed"` | `0` | Terminal error (see `error` field) |
| `cancelled` | `"Cancelled"` | `0` | Cancelled via `DELETE /v1/jobs/{job_id}` |

Also returns: `job_id`, `doctor_id`, `model_id`, `lane`, `lane_reason`, `duration_sec`, `eta_sec`, `queue_position`, `queue_wait_sec`, `processing_sec`, `has_stage_b`, `client_job_ref`, `batch_id`, `created_at`, `started_at`, `finished_at`, `error`.

---

### 5.4 Stream Job Progress (SSE) — `GET /v1/jobs/{job_id}/events`

Server-Sent Events (`text/event-stream`) emitting `event: status` JSON payloads (identical schema to `GET /v1/jobs/{job_id}`), `: keepalive` comments every `15s`, and closing automatically on `done`, `failed`, or `cancelled`.

---

### 5.5 Retrieve Completed Result — `GET /v1/jobs/{job_id}/result`

- **`202 Accepted`:** job still in flight (returns status dict).
- **`200 OK`:** complete payload containing:
  - Stage A transcript fields (`raw_text`, `clean_text`, `resolved_model_id`, `audio_duration_sec`, `low_conf_spans`, `review_flags`, `filename_meta`)
  - Optional `smart_review` (repaired text, patches, `model_id`, `usage: { input_tokens, output_tokens }`) or `smart_review_error`
  - Optional `document`:
    - `doc_id` (pass to `GET /api/download/{doc_id}?fmt=docx`)
    - `output_filename`
    - `structured` (JSON sections + header + `model_used` + `usage`)
    - `validation` (quality checks / warnings)
    - `bedrock_fallback_used`, `bedrock_error`
    - `rendered_txt`, `docx_download_url`, `txt_download_url`
  - Optional `document_error` (e.g., `"blocked_residual_phi"` or exception class name — Stage A + B1 output is preserved)
- **`410 Gone`:** job was cancelled.
- **`500 Internal Server Error`:** transcription failed (sanitized error message).

> **Important safety handling:** Always check for `smart_review.model_id === "blocked_residual_phi"`, `document_error === "blocked_residual_phi"`, `smart_review_error`, or `bedrock_fallback_used === true`, and display a clear clinician review warning if present.

---

### 5.6 Download Generated `.docx` / `.txt` — `GET /api/download/{doc_id}?fmt=docx|txt`

Downloads the rendered note from your tenant-isolated output folder (`Content-Disposition: attachment`). Store the file inside your EHR immediately, then call `DELETE /v1/jobs/{job_id}`.

---

### 5.7 Cancel / Purge Job (Recommended Post-Store Cleanup) — `DELETE /v1/jobs/{job_id}`

Cancels a queued/in-flight job or purges a completed job's generated `.docx`/`.txt` files immediately after your backend has saved them.

**Response (`200 OK`):**
```json
{ "status": "deleted", "job_id": "job_9f4c2a1b8e7d" }
```

---

### 5.8 Templates — `GET /api/templates` & `POST /api/templates/upload`

- **`GET /api/templates?doctor_id=<optional_doctor_code>`:** Lists built-in templates (`source: "builtin"`) merged with your clinic's custom uploaded templates (`source: "custom"`).
- **`POST /api/templates/upload` (`multipart/form-data`):**
  - Fields: `file` (`.docx` only, `<= 10 MB`), `doctor_id` (optional clinician folder name).
  - Scrubs unsafe metadata/XML, saves atomically under your tenant folder, and syncs to `tenants/<tenant_slug>/templates/<doctor_folder>/<safe_name>` on S3 (encrypted with `SSE-KMS` or `AES256`).
  - Returns `template_id`, `display_name`, `sections`, `scrub_notes`, `s3_synced`, `s3_key`, and refreshed `templates` array.

---

### 5.9 Additional Endpoints

| Method & Path | Purpose | Notes |
| --- | --- | --- |
| `POST /api/transcribe` | Synchronous audio-only transcription (multipart) | Best for short `<= 30s` tests only; prefer `POST /v1/jobs` in production. |
| `POST /api/prior-docs/upload` | Index prior `.docx`/`.txt` note for longitudinal context | Tenant-isolated; `.docx` scrubbed for archive safety. |
| `GET /api/prior-docs/search` | Search tenant's indexed prior docs (`doc_id`, `record_number`, `patient_name`, `visit_date`) | Auto-purged on artifact TTL. |
| `POST /api/generate-document` | Standalone Stage B2 structuring (built-in templates only) | For custom tenant templates, use `POST /v1/jobs` with `template_s3_key`. |
| `POST /api/repair-terms` | Standalone Stage B1 term repair (`Claude Sonnet 5.5`) | Runs `PhiVault` before Bedrock. |
| `POST /api/proofread-transcript` | Standalone Stage B1 proofreading (`Claude Sonnet 5.5`) | `mode`: `"apply_patches"` or `"suggest"`. |
| `DELETE /api/session-artifacts` | Wipe caller tenant's generated docs & prior-doc store | Immediate tenant cleanup. |

---

### 5.10 HTTP Error Codes

| Code | Meaning | Recommended Client Action |
| --- | --- | --- |
| `200` / `202` | Success / Accepted & queued | Proceed or poll / await webhook. |
| `400` | Invalid input (`.ds2`, bad JSON, empty file, unsafe webhook URL, invalid `smart_review_mode`) | Fix request; **do not** blindly retry. |
| `401` | Missing, invalid, or revoked API key | Verify key / alert ops; **do not** retry. |
| `403` | Unauthorized `doctor_id`/`model_id`, or cross-tenant `s3_key`/`template_s3_key` | Verify tenant prefix and key permissions. |
| `404` | Job ID or S3 object not found (or belongs to another tenant) | Confirm `s3_key` upload completed or check job TTL expiry. |
| `410` | Job was cancelled | Do not retry fetching result. |
| `413` | File exceeds size limit (`50 MB` audio / `10 MB` doc) | Compress/split audio or request cap increase. |
| `429` | Rate limit exceeded (`rate_limit_rpm`) | Wait **`Retry-After`** seconds and retry with backoff. |
| `502` | Upstream S3 `head_object` error | Retry with exponential backoff. |
| `503` | Queue full (`SCRIBIN_MAX_QUEUE_DEPTH`) or S3 bucket unconfigured | Wait **`Retry-After: 5`** seconds and retry. |

---

## 6. Webhooks & Signature Verification

When `webhook_url` is supplied on JSON `POST /v1/jobs`, ScribinAI sends a signed **`POST`** callback when the job reaches `done` or `failed`.

### Outbound Headers
```http
Content-Type: application/json
X-Scribin-Event: job.done
X-Scribin-Delivery-Id: dlv_4a9c1e0b7f32d188
X-Scribin-Timestamp: 1798732800
X-Scribin-Signature: t=1798732800,v1=<64-char-lowercase-hex-hmac-sha256>
```

### Zero-PHI Webhook Payload Example
```json
{
  "event": "job.done",
  "delivery_id": "dlv_4a9c1e0b7f32d188",
  "job_id": "job_9f4c2a1b8e7d",
  "client_job_ref": "enc_10492",
  "batch_id": "batch_2026_12_31_am",
  "tenant_slug": "yourclinic_a1b2c3d4",
  "doctor_id": "GENERAL_v2",
  "resolved_model_id": "GENERAL_v2",
  "status": "done",
  "audio_duration_sec": 182.4,
  "processing_sec": 18.72,
  "stage_b_used": true,
  "doc_id": "doc_8c1122aabb33",
  "result_url": "/v1/jobs/job_9f4c2a1b8e7d/result",
  "docx_download_url": "/api/download/doc_8c1122aabb33?fmt=docx",
  "error": "",
  "finished_at": 1798732800.412
}
```

### Signature Formula & Retry Policy
- **Signing string:** `"{timestamp}." + raw_utf8_body_bytes`
- **Algorithm:** `HMAC-SHA256` using your shared `SCRIBIN_WEBHOOK_SECRET`, lowercase hex encoded.
- **Replay guard:** Reject any delivery where `|now_unix_sec - timestamp| > 300`.
- **Retries:** Retried on network error (`0`), `408`, `429`, or `5xx` with delays **`2s`, `6s`, `15s`** (`±15%` jitter; **`4` total attempts**, `10s` timeout each). `400`/`401`/`403`/`404` are not retried.
- **Idempotency:** Deduplicate deliveries on **`delivery_id`** or **`job_id`**, and return HTTP `200` promptly (process downloads asynchronously so your handler responds in `< 2s`).

### Verification Example — Node.js (Express)
```javascript
const crypto = require("crypto");

function verifyScribinWebhook(rawBodyBuffer, sigHeader, tsHeader, secret, maxSkewSec = 300) {
  if (!sigHeader || !secret) return false;
  const parts = Object.fromEntries(
    sigHeader.split(",").map((kv) => kv.trim().split("=", 2))
  );
  const ts = Number(parts.t);
  const v1 = String(parts.v1 || "").toLowerCase();
  if (!Number.isSafeInteger(ts) || ts <= 0 || !/^[0-9a-f]{64}$/.test(v1)) return false;
  if (tsHeader && Number(tsHeader) !== ts) return false;

  const nowSec = Math.floor(Date.now() / 1000);
  if (Math.abs(nowSec - ts) > maxSkewSec) return false;

  const msg = Buffer.concat([Buffer.from(`${ts}.`, "utf8"), rawBodyBuffer]);
  const expected = crypto.createHmac("sha256", secret).update(msg).digest("hex");
  const a = Buffer.from(v1, "hex");
  const b = Buffer.from(expected, "hex");
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}

// Mount with express.raw({ type: "application/json" }) so rawBodyBuffer is exact bytes!
app.post("/webhooks/scribin", express.raw({ type: "application/json" }), (req, res) => {
  const ok = verifyScribinWebhook(
    req.body,
    req.header("X-Scribin-Signature"),
    req.header("X-Scribin-Timestamp"),
    process.env.SCRIBIN_WEBHOOK_SECRET
  );
  if (!ok) return res.status(401).json({ error: "invalid_signature" });

  const event = JSON.parse(req.body.toString("utf8"));
  res.status(200).json({ ok: true }); // Acknowledge fast, fetch result/docx in background
  enqueueResultDownload(event.job_id, event.doc_id);
});
```

### Verification Example — Python (FastAPI)
```python
import hashlib, hmac, json, time
from fastapi import FastAPI, Header, HTTPException, Request

app = FastAPI()

def verify_scribin_signature(raw_body: bytes, sig_header: str, ts_header: str, secret: str, max_skew: int = 300) -> bool:
    parts = dict(item.strip().split("=", 1) for item in sig_header.split(",") if "=" in item)
    try:
        ts = int(parts.get("t", "0"))
    except ValueError:
        return False
    if ts_header and int(ts_header) != ts:
        return False
    if abs(int(time.time()) - ts) > max_skew:
        return False
    sig = parts.get("v1", "").lower()
    if len(sig) != 64:
        return False
    msg = f"{ts}.".encode("utf-8") + raw_body
    expected = hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected)

@app.post("/webhooks/scribin")
async def scribin_webhook(
    request: Request,
    x_scribin_signature: str = Header(default=""),
    x_scribin_timestamp: str = Header(default=""),
):
    raw_body = await request.body()
    if not verify_scribin_signature(raw_body, x_scribin_signature, x_scribin_timestamp, WEBHOOK_SECRET):
        raise HTTPException(status_code=401, detail="Invalid signature")
    payload = json.loads(raw_body.decode("utf-8"))
    # Acknowledge fast; fetch /v1/jobs/{job_id}/result and /api/download/{doc_id}?fmt=docx asynchronously
    return {"ok": True, "job_id": payload["job_id"]}
```

---

## 7. Quickstart Examples

### cURL — Submit S3 Job & Download `.docx`
```bash
# 1. Submit job
curl -X POST "https://<scribinai-host>/v1/jobs" \
  -H "Authorization: Bearer $SCRIBIN_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "s3_key": "tenants/<your_tenant_slug>/audio/visit_001.m4a",
    "doctor_id": "GENERAL_v2",
    "filename": "visit_001.m4a",
    "template_id": "connecticut_followup_tel",
    "run_smart_review": true,
    "smart_review_mode": "apply_patches",
    "patient_meta": {
      "patient_name": "Jane Doe",
      "dob": "05/12/1980",
      "visit_date": "12/31/2026"
    },
    "webhook_url": "https://api.yourclinic.com/webhooks/scribin",
    "client_job_ref": "enc_10492"
  }'

# 2. Fetch completed result
curl -H "Authorization: Bearer $SCRIBIN_API_KEY" \
  "https://<scribinai-host>/v1/jobs/<job_id>/result"

# 3. Download formatted DOCX
curl -L -H "Authorization: Bearer $SCRIBIN_API_KEY" \
  "https://<scribinai-host>/api/download/<doc_id>?fmt=docx" -o note.docx

# 4. Purge job & generated artifacts immediately after storing note.docx
curl -X DELETE -H "Authorization: Bearer $SCRIBIN_API_KEY" \
  "https://<scribinai-host>/v1/jobs/<job_id>"
```

---

## 8. Billing & Metering (Zero-PHI, Idempotent)

ScribinAI bills **only completed (`status = "done"`) jobs** — failed jobs, cancelled jobs, and webhook retries are **never double-charged** (deduplicated strictly by `job_id`).

Each completed billing event records:
- **`audio_duration_sec`** *(prefers decoded Stage A duration over file header, ensuring accuracy on `.webm` recordings)*
- **`resolved_model_id`** *(e.g., `GENERAL_v2` vs specialist adapter)*
- **Stage B1 Smart Review tokens** (`sr_model_id`, `sr_tokens_in`, `sr_tokens_out` — Claude Sonnet 5.5)
- **Stage B2 Structuring tokens** (`struct_model_id`, `struct_tokens_in`, `struct_tokens_out` — Claude Haiku 5.5)

---

## 9. Clinic Go-Live Integration Checklist

- [ ] Confirm signed **AWS BAA** and **ScribinAI BAA** are executed.
- [ ] Keep `SCRIBIN_API_KEY` and `SCRIBIN_WEBHOOK_SECRET` strictly in your backend secret store (never in frontend code).
- [ ] Upload audio directly to `tenants/<your_tenant_slug>/audio/...` using short-lived presigned S3 PUT URLs (`3–5` parallel uploads max for bulk queues).
- [ ] Submit jobs using JSON `POST /v1/jobs` with `allow_base_fallback: false` and `smart_review_mode: "apply_patches"` (or `"suggest"`).
- [ ] Handle HTTP `429` and `503` using `Retry-After` backoff.
- [ ] Verify HMAC-SHA256 webhook signatures on **raw request bytes** with a `300s` replay guard, acknowledge with `200` promptly, and deduplicate by `delivery_id` / `job_id`.
- [ ] Surface clinician review warnings if `blocked_residual_phi`, `smart_review_error`, or `bedrock_fallback_used` is flagged.
- [ ] Save the `.docx` inside your EHR, then immediately call `DELETE /v1/jobs/{job_id}`.
- [ ] Run at least one end-to-end staging test verifying **Follow-Up Note** and **New Patient Evaluation** `.docx` formatting, `DOB` / `DOI` / `visit_date`, and allergy phrases (`NKDA` / drug allergies) before clinical rollout.

---

### Frequently Asked Questions (Quick Answers for Clinic Teams)

- **Can we keep our own website and EHR?** Yes. ScribinAI has zero UI lock-in — your doctors stay inside your existing portal, and we simply plug in behind the scenes via API.
- **How fast is transcription?** A typical 10-minute recording finishes speech-to-text in seconds on GPU (`~128×` real-time batched), plus a few seconds for proofreading and `.docx` formatting.
- **Do you train on our patient data automatically?** No. Customer audio is never used for shared training unless your organization explicitly requests and signs off on a **private, clinic-isolated specialist adapter** (Section 1.1).
- **What happens if our server misses a webhook?** You can always fall back to polling `GET /v1/jobs/{job_id}` (within the retention window), and ScribinAI automatically retries failed webhook deliveries `4` times.

---

*For onboarding credentials, `tenant_slug` provisioning, custom clinic/doctor model training, or webhook allowlisting, contact your ScribinAI engineering lead.*
