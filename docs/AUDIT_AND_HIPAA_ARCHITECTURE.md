# ScribinAI Verified Codebase Audit, Columna Future Treatment Letter RCA & HIPAA Bedrock Architecture

**Workspace**: `b:\ScribinAi_model`  
**Scope**: Stage 6–7 template introspection, AWS Bedrock `converse` tool-use structuring, `.docx` rendering, Columna Future Treatment Letter root-cause analysis (R1), and HIPAA-compliant Bedrock API data arrangement with local 18-identifier Safe Harbor vault & zero-PHI audit logging (R2).

---

## 1. R1 — Verified Mechanics of Template Introspection, Bedrock `converse`, Validation & `.docx` Rendering

### 1.1 Template Discovery & Slot Introspection (`pipeline/templates_registry.py`)

1. **Curated & Dynamic Registry (`TEMPLATES`, `discover_templates`)**:
   - `TEMPLATES` (`pipeline/templates_registry.py`, lines 860–952) defines 6 curated `TemplateSpec` entries: `connecticut_followup_tel`, `connecticut_followup`, `carolina_new_patient`, `connecticut_surgical_cost`, `columna_followup`, and `columna_new_patient`.
   - `discover_templates(templates_dir)` (lines 962–1016) enumerates `*.docx` (skipping `~$*`), maps curated filenames via `filename.lower()`, and invokes `_cached_introspect` -> `introspect_docx_template(docx_path, curated=curated)` (lines 446–779).
   - `scrub_docx_template_bytes(raw_bytes)` (lines 399–433), invoked on template upload (`app.py`, line 270), strips `word/comments*.xml`, `<w:smartTag>` blocks containing `MM/DD/YYYY` dates, `<w:del>`, and `<w:vanish/>` runs.
2. **Header, Body, Table & Placeholder Extraction (`introspect_docx_template`, lines 446–779)**:
   - Page headers (`first_page_header`, `header`, `even_page_header`) are scanned for `Label:` prefixes matching `_HEADER_KEY_PAT` (lines 264–270) to populate `header_fields`.
   - `doc.element.body` children (`w:p` and `w:tbl`) are walked in visual order:
     - Signature lines matching `_SIGNATURE_STOP_RE` (lines 272–277) are skipped.
     - `is_cost_letter = True` triggers and **breaks out of the body loop** if `"COST LETTER"` appears in the title or a paragraph starts with `"to whom it may concern"` (lines 511–520).
     - `{{tag}}` / `[[tag]]` placeholders are parsed via `parse_placeholder_tag` (lines 324–330, 522–538), extracting optional `__format_hint` sanitized via `sanitize_format_hint` (lines 310–321).
     - Header lines (`hm` at line 542) and Review of Systems (`ROS`) subsystems (`in_ros` at lines 547–566) are separated from clinical body headings.
     - Labeled body headings match `bm = re.match(r"^([A-Za-z0-9][A-Za-z0-9 &,/'\-]{1,50}):\s*(.*)$", t)` (line 569); standalone bold headings without colons match `any(r.bold for r in p.runs) and len(t.split()) <= 5 and ":" not in t and not t.endswith(".")` (line 587).
     - Word tables (`w:tbl`, lines 596–693) are inspected for pair-wise `Label:` / blank cells, row-0 column-header + row-1 blank cells, and inline `{{tag}}` / `Label:` cells.
   - For dynamic (non-curated) templates (lines 741–779), a synthetic `"imaging"` slot is appended if absent (lines 756–759), and `default_doctor_id` is inferred from filename/tail (`DC-22089` for `"columna"`/`"roush"`, `DC-22380` for `"highsmith"`, else `DC-22248`, lines 764–766).
3. **Text Extraction & Selection (`para_full_text`, `select_best_template`, `get_doctor_signature`)**:
   - `para_full_text(para)` (lines 333–356) walks paragraph XML recursively, omitting `<w:del>`, comment markers, and `<w:vanish/>` runs, while concatenating `<w:t>` inside `<w:smartTag>` wrappers.
   - `select_best_template(transcript, doctor_id, templates_dir)` (lines 1047–1112) scores candidates using `is_cost` (`+50`/`-50` swing at lines 1059–1079), `has_followup` (`+12` at line 1086), doctor affinity (`+8`), and slot label overlap.
   - `get_doctor_signature` (lines 1115–1141) checks `DOCTOR_SIGNATURES[did]` first and consults `spec.default_doctor_id` only when `base_sig is None`.

### 1.2 AWS Bedrock `converse` Tool-Use Structuring (`pipeline/structurer.py` & `pipeline/prior_docs.py`)

1. **Pre-Bedrock Local Steps (`structure_clinical_transcript`, lines 925–1071)**:
   - Resolves `"auto"` via `select_best_template`.
   - Previously called `extract_and_redact_phi(cleaned_transcript, patient_meta=patient_meta)` (lines 203–268), which masked **only 4 header fields** (`patient_name` -> `[PATIENT_NAME]`, `record_number` -> `[RECORD_ID]`, `dob` -> `[DOB]`, `doi` -> `[DOI]`).
   - Runs Stage 6A `resolve_prior_references` (`pipeline/prior_docs.py`, lines 421–525) locally against `PriorDocStore`, then applies `reverse_repl` on `prior_res["resolved"]`.
2. **Dynamic Tool Schema & Prompt Construction (`_build_tool_schema`, `_build_prompts`)**:
   - `_build_tool_schema(spec)` (lines 284–383) emits a Bedrock `converse` `toolConfig` forcing `toolChoice={"tool": {"name": "emit_structured_document"}}`:
     - `cost_letter` schema (`required`: `salutation`, `intro_line`, `conditions`, `recommendation_and_cost`, `closing_line`, `contextual_repairs`).
     - `clinical_note` schema (`required`: `sections`, `extra_sections`, `ros_overrides`, `ros_keep_defaults`, `contextual_repairs`), dynamically building `sections.properties` from `spec.sections` and `spec.field_slots` with `_resolve_slot_description(spec, slot)` (lines 51–67).
     - Both kinds include `header_fields` (with `dictating_provider`), `extra_sections`, `contextual_repairs`, and `provenance`.
   - `_build_prompts(...)` (lines 386–440) embeds `spec.header_fields`, `<TEMPLATE_FORMAT_HINTS>` (untrusted metadata), `spec.ros_defaults`, `RESOLVED PRIOR DOCUMENT SNIPPETS`, `LOW_CONFIDENCE_SPANS & ASR_REVIEW_FLAGS`, and `CLEANED TRANSCRIPT`.
3. **Bedrock Invocation, Fallback, Rehydration & Repair (`_invoke_bedrock`, `_fallback_structure`, `_assemble_structured_doc`)**:
   - `_invoke_bedrock` (lines 692–753) invokes `boto3.Session(...).client("bedrock-runtime").converse(...)`, validates JSON output via `_validate_tool_output_schema` (lines 674–689), and retries up to 2 attempts (omitting `temperature` for Haiku 5 / Claude 5 models or on deprecation errors).
   - If Bedrock is disabled or fails, `_fallback_structure` (lines 443–671) deterministically maps headings and spoken cues (`strip_header_preamble`, lines 159–164).
   - `_rehydrate_value` (lines 271–281) replaces `repl_map` tokens before `_assemble_structured_doc` (lines 756–910).
   - When `auto_repair=True` and `sentence_coverage_pct < 98.0` or `issues` is non-empty, 1 closed-loop Bedrock repair pass runs (lines 1028–1069).

### 1.3 Faithfulness Validation (`pipeline/validator.py`) & `.docx` Injection (`pipeline/docx_renderer.py`)

1. **Validator (`validate_structured_document`, `pipeline/validator.py`, lines 68–314)**:
   - Audits `contextual_repairs` against `doc.flags` and `low_conf_spans` (lines 89–134).
   - Checks `_SCORE_OR_DOSE_RE`, `_SPINE_CODE_RE`, `_LATERALITY_RE`, and lexicon drug names in non-default sections against `cleaned_transcript` + `prior_doc_resolutions` (lines 139–214).
   - Enforces spoken `"under <Section> put ..."` placement (lines 216–238), sentence coverage (`>= 95%`, lines 240–289), and schema key completeness (lines 291–300).
2. **`.docx` Rendering (`render_docx_bytes`, `pipeline/docx_renderer.py`, lines 858–878)**:
   - Clones `spec.path()`, marks `PAGE` fields dirty (`_mark_page_fields_dirty`, lines 217–234), populates headers/footers/body/table header labels (`_populate_headers`, lines 346–403), renders `cost_letter` (`_render_cost_letter`, lines 719–765) or `clinical_note` (`_render_clinical_note`, lines 470–716), and updates tail/table/footer signatures (`_update_signature_block`, lines 421–467).
   - `_set_label_value_para` (lines 51–89) and `_set_plain_para_text` (lines 92–103) call `_strip_inline_xml_wrappers` (lines 36–41) to remove `<w:smartTag>` and `<w:customXml>` before writing `runs[0]` and `runs[1]`.

---

### 1.4 Exact Code-Level Root Causes of All 4 Columna Future Treatment Letter Defects

> Note: Columna Future Treatment Letters follow a 3-section narrative letter structure (synthetic example): header (`Patient Name:`, `Record #:`, `Date:`, `Date of Birth:`, `Date of Injury:`), `Dear Mr. <Surname>:`, `Below is your summary of your history in my office:`, `Final Diagnoses:`, `Below is your estimated future treatment:`, and signature (`Thomas F. Roush, M.D.` / `Spine Surgeon` / `TFR/pmt` / `Dictated but not proofread`).

| # | Defect | Exact Verified Code-Level Root Causes |
|---|---|---|
| **1** | **Malformed 4-part slash date (`10/01/17/2026`)** | **(a) ASR & `postprocess.py` 4-part propagation**: Whisper ASR emits 4-part slash dates on stuttered date dictations (observed in evaluation CSVs). In `postprocess.py` line 75, `_FULL_NUMERIC_DATE_RE` (`\b(\d{1,2})[/-](\d{1,2})[/-]((?:19|20)\d{2})\b`) lacks slash boundaries (`(?<![\d/-])...(?![\d/])`), so `format_dates_mdyy` (lines 384–398) rewrites the trailing `01/17/2026` inside `10/01/17/2026` into `10/01/17/26` without rejecting or repairing the 4-part structure. **(b) `structurer.py` & `validator.py` lack boundary and calendar checks**: `_HEADER_EXTRACTION_RE["visit_date"]` (`pipeline/structurer.py`, lines 127–131) lacks trailing `(?![/\d-])`, truncating `10/01/17/2026` to `10/01/17`. Meanwhile `_assemble_structured_doc` (lines 769–783) accepts Bedrock `header_fields["visit_date"]` with zero 4-part-slash or `datetime.date` validation, and `validator.py` never checks header dates. *(Defensive XML wrapper hardening in `_strip_inline_xml_wrappers` also strips `<w:sdt>`, `<w:ins>`, and non-field `<w:fldSimple>` for arbitrary uploads.)* |
| **2** | **Unfilled `Dear Mr.` salutation** | **(a) Introspection skips salutations**: In `pipeline/templates_registry.py` `introspect_docx_template`, `"Dear Mr."` has no colon (failing `hm` at line 542 and `bm` at line 569, whose character class `[A-Za-z0-9 &,/'\-]` also excludes `.`) and ends with `.` (failing standalone bold check `not t.endswith(".")` at line 587). `is_cost_letter` triggers only on `"COST LETTER"` or `"to whom it may concern"` (lines 511–520), so no `salutation` slot is registered. **(b) Structurer omits salutation**: `_build_tool_schema` (`pipeline/structurer.py`, lines 320–380) emits `salutation` only when `spec.kind == "cost_letter"`. **(c) Renderer ignores `Dear Mr.`**: `_render_clinical_note` (`pipeline/docx_renderer.py`, lines 470–716) has zero salutation handling, and `_render_cost_letter` (line 729) matches only `.startswith("to whom")`, leaving `"Dear Mr."` untouched. |
| **3** | **100% blank body sections** (`Below is your summary of your history in my office:`, `Final Diagnoses:`, `Below is your estimated future treatment:`) | **(a) `select_best_template` cost-letter hijack (`pipeline/templates_registry.py`, lines 1059–1086)**: `is_cost` matches `"estimated cost"` (present in future treatment surgical estimates), giving `cost_letter` a `+50` boost and `-50` penalty to every `clinical_note` template; `\bfollowup\b` (`+12`, line 1086) also misroutes letters mentioning `"followed up"` to `columna_followup`. **(b) Introspection & synthetic slot bugs (`pipeline/templates_registry.py`)**: Line 569 `bm` caps headings at 51 chars (`{1,50}`), dropping longer headings like `"Below is the summary of your medical history in my office:"` (57 chars); line 587 misses style-bold (`Heading 1`/`2`) and 6–12 word colonless headings; `_SECTION_ALIASES` (lines 224–229) omits `"final diagnoses"` -> `"diagnostic_assessment"`; and line 759 injects a synthetic `imaging` slot that captures MRI/future-care prose in `_fallback_structure`. **(c) Schema & renderer mismatches (`structurer.py` + `docx_renderer.py`)**: Bedrock `extra_sections` are never promoted into matching empty template slots; in `docx_renderer.py`, `built_targets` (lines 483–523) force `:` (`bt[0].match(f"{lbl_core}:")`), failing colonless headings; `assess_para` (line 604) matches only `Diagnostic Assessment|Impression` (ignoring `Final Diagnoses:`), dropping `diagnostic_assessment` at lines 663–678; multi-line prose is forced into `List Bullet` paragraphs (lines 625–643); and trailing blank spacer paragraphs after headings are never collapsed. |
| **4** | **`TFR/pmt` overwritten by `MD/pmt`** | **Verified in `Followup Note template - Columna.docx` (`P[36]`) and `New Patient Evaluation Template - Columna.docx` (`P[53]`)**: Template XML stores `TFR` inside `<w:smartTag w:element="country-region">` / `<w:place>` followed by `<w:r><w:t>/pmt</w:t></w:r>`. `para_full_text(p)` returns `"TFR/pmt"`. `app.py` `/api/health` sorts `"GENERAL"` first (line 134) and sets `default_doc = "GENERAL"` (line 185), while `DOCTOR_SIGNATURES["GENERAL"]` (`templates_registry.py`, lines 60–66) defines `name_line=""`, `credential_line=""`, `dictation_initials="MD/pmt"`. `get_doctor_signature("GENERAL", ...)` returns `DOCTOR_SIGNATURES["GENERAL"]` directly. `_update_signature_block` (`docx_renderer.py`, line 451) matches `^(?:[A-Z]{2,5})?/pmt$` on `"TFR/pmt"` and calls `_set_plain_para_text(p, "MD/pmt")`, deleting `<w:smartTag>` (`TFR`) and writing `MD/pmt` beneath the untouched `Thomas F. Roush, M.D.` / `Spine Surgeon` lines. |

---

## 2. R2 — HIPAA-Compliant AWS Bedrock API Data Arrangement & Temporary Local PHI Vault

### 2.1 AWS Bedrock HIPAA Compliance Posture

1. **AWS BAA & Service Eligibility**:
   - Amazon Bedrock is an AWS HIPAA-eligible service. Production deployments MUST execute the AWS Business Associate Addendum (BAA) via AWS Artifact for the target AWS account(s) prior to transmitting any clinical payload (even de-identified/tokenized payloads).
2. **Zero Data Retention & No Model Training**:
   - By default, AWS Bedrock does not retain prompts or model completions, does not use API payloads to train Amazon or third-party foundation models (e.g., Anthropic Claude, Amazon Nova), and does not share payloads across customers.
   - **Mandatory Account Control — Model Invocation Logging**: Bedrock Model Invocation Logging (`PutModelInvocationLoggingConfiguration`) MUST remain **disabled** in production (or, if mandated by compliance, strictly exclude prompt/completion bodies or route only non-PHI metadata to an isolated, BAA-covered, KMS-encrypted S3/CloudWatch destination). Runtime IAM roles MUST explicitly deny `bedrock:PutModelInvocationLoggingConfiguration`.
3. **Transport, Region Pinning & IAM Least Privilege**:
   - **TLS 1.2+ & Explicit Client Configuration**: `boto3.client("bedrock-runtime")` MUST use `botocore.config.Config(signature_version="v4", retries={"max_attempts": 2, "mode": "standard"}, connect_timeout=10, read_timeout=60)` over HTTPS (TLS 1.2+).
   - **US-Region Pinning**: `_invoke_bedrock` enforces an approved US region allowlist (`{"us-east-1", "us-west-2", "us-gov-west-1"}`, configurable via `SCRIBIN_ALLOWED_BEDROCK_REGIONS`) and uses US inference profiles (`us.anthropic.*`, `us.amazon.*`) so inference traffic never leaves US jurisdictions.
   - **Least-Privilege IAM**: Runtime roles permit only `bedrock:InvokeModel` and `bedrock:Converse` scoped to approved model/inference-profile ARNs.
   - **Optional AWS PrivateLink**: Production VPC deployments can route `com.amazonaws.<region>.bedrock-runtime` through an AWS PrivateLink interface VPC endpoint to eliminate public-internet egress.
4. **Zero-PHI Application & Error Logging Hygiene**:
   - Application logs, validation payloads, `StructuredDocument.bedrock_error`, `flags`, `HTTPException.detail` (`app.py`, line 366), and `outputs/logs/phi_audit.jsonl` MUST NEVER record raw transcripts, prompts, `patient_meta`, `header` fields, `prior_doc` snippets, or raw `repl_map` entries. Error strings are scrubbed through `PhiVault.sanitize_error(...)`.

### 2.2 Local 18-Identifier Safe Harbor Scrubber & Temporary TTL Vault (`pipeline/phi_vault.py`)

Before any external Bedrock `converse` call, `PhiVault` replaces **all 18 HIPAA Safe Harbor identifiers (§164.514(b)(2)(i))** across headers, free-text transcripts, resolved prior-document snippets, `low_conf_spans`, and `asr_review_flags` using **longest-match-first, non-overlapping span substitution** (never re-scanning inserted `[...]` tokens):

| # | Safe Harbor Identifier | Local Vault Token(s) | Guards & Variant/Overlap Behavior |
|---|---|---|---|
| 1 | **Names** | `[PATIENT_NAME]`, `[PATIENT_SURNAME]`, `[PERSON_N]` | Distinct `[PATIENT_SURNAME]` for surname-only salutations (`Dear Mr. Ortiz:` -> `Dear Mr. [PATIENT_SURNAME]:`) so rehydration never expands `"Ortiz"` to `"Angel Ortiz"`. Distinct per-surface-form tokens (`[PERSON_1]` for `"Jane A. Doe, D.O."`, `[PERSON_2]` for `"Dr. Doe"`) prevent `"Dr. Dr. ..."` duplication. Preserves `preserve_names` (dictating/signing physician) and clinical eponyms (`Spurling`, `Hoffmann`, `Babinski`, `Chiari`, `Tinel`, `Phalen`, `Lasegue`, `Patrick`, `FABER`, etc.). |
| 2 | **Geographic subdivisions (< State)** | `[ADDRESS_N]`, `[LOC_N]`, `[ORG_N]`, `[ZIP_N]` | Matches street addresses, PO Boxes, `City, State`, counties, and Title-Case healthcare facilities (`Oakwood Medical Center`, `Sunrise MRI`). ZIP codes MUST be **context-anchored** (after state or `ZIP:`), preventing false redaction of 5-digit CPT codes (`22551`, `63047`). |
| 3 | **Dates (except year) & Ages >= 90** | `[DOB]`, `[DOI]`, `[VISIT_DATE]`, `[DATE_N]`, `[AGE_90_PLUS_N]` | Matches consistent-separator numeric dates (`MM/DD/YYYY`, `MM-DD-YY`), malformed 4-part slash dates (`10/01/17/2026`), ISO dates, month-name dates (`August 19, 2024`, `March 15`), and ages `>= 90`. Guards clinical scores (`6-7/10`, `5-/5`), spine levels (`C3-4`, `L4-S1`), doses (`300 mg`), currency (`$180,000`), and ages `<= 89`. |
| 4 | **Telephone numbers** | `[PHONE_N]` | US/international 10-digit formats (`(555) 234-5678`, `555-234-5678`, `+1-555-234-5678`). |
| 5 | **Fax numbers** | `[FAX_N]` | Context-anchored `Fax:` / `Facsimile:` numbers prioritized over generic phone numbers. |
| 6 | **Email addresses** | `[EMAIL_N]` | Standard RFC-like email addresses. |
| 7 | **Social Security numbers** | `[SSN_N]` | `NNN-NN-NNNN` and labeled 9-digit `SSN: ...`. |
| 8 | **Medical record numbers** | `[RECORD_ID]`, `[ID_N]` | Primary chart/record number -> `[RECORD_ID]` (backward-compatible); additional `MRN`/`Chart #`/`Medicare #` -> `[ID_N]`. |
| 9 | **Health plan beneficiary numbers** | `[ID_N]` | `Policy #`, `Member ID`, `Subscriber ID`, `Medicaid #`, `Group #`. |
| 10 | **Account numbers** | `[ID_N]` | `Account #`, `Acct #`. |
| 11 | **Certificate / license numbers** | `[ID_N]` | `License #`, `DL #`, `Certificate #`, `DEA #`, `NPI #`. |
| 12 | **Vehicle identifiers / serials / plates** | `[ID_N]` | `VIN ...`, `License Plate # ...`. |
| 13 | **Device identifiers / serials / UDI** | `[ID_N]` | `Serial #`, `UDI`, `Device ID`, `Implant ID`. |
| 14 | **Web URLs** | `[URL_N]` | `http(s)://...`, `www....`. |
| 15 | **IP addresses** | `[IP_N]` | IPv4 and IPv6 addresses. |
| 16 | **Biometric identifiers** | `[BIOMETRIC_N]` | Audio remains strictly local (`infer.py`; `/api/transcribe` unlinks temp audio in `finally:`); text biometric references (`voiceprint ID`, `fingerprint ID`, `retinal scan ID`) tokenize to `[BIOMETRIC_N]`. |
| 17 | **Full-face photographic images** | `[ID_N]` (if text ref) | Local `.docx` embedded binary images are never serialized into Bedrock `converse` payloads; text `photo ID` references tokenize to `[ID_N]`. |
| 18 | **Any other unique identifying number** | `[ID_N]` | `Claim #`, `Case #`, `Docket #`, `Reference #`. |

### 2.3 Vault Lifecycle, Fail-Closed Expiry & Zero-PHI Audit Logging

- **Thread-Safe TTL Storage (`PhiVault`)**: Protected by `threading.RLock` with configurable `default_ttl_sec` (`3600.0` default, or `SCRIBIN_PHI_VAULT_TTL_SEC`).
  - *One-shot mode* (default in `structure_clinical_transcript`): creates an ephemeral session and calls `purge_session(session_id)` inside `finally:` immediately after local rehydration so zero PHI lingers in memory.
  - *Stateful mode* (API / multi-step workflows): retains mappings up to `ttl_sec`, lazily running `purge_expired()` on every vault operation (`create_session`, `redact_text`, `redact_value`, `rehydrate`, `purge_session`).
- **Fail-Closed Rehydration**: Calling `PhiVault.rehydrate(session_id, value)` on an expired or unknown `session_id` purges expired entries, logs `PURGE_EXPIRED`, and raises `PhiSessionExpiredError` (preventing placeholder tokens from silently entering rendered `.docx` output).
- **Non-PHI Structured Audit Log (`PhiAuditLogger`)**: Writes JSONL records (`outputs/logs/phi_audit.jsonl`, plus thread-safe in-memory buffer) with fields `ts_utc`, `event` (`SESSION_CREATE`, `REDACT`, `BEDROCK_REQUEST`, `REHYDRATE`, `PURGE_EXPIRED`, `PURGE_EXPLICIT`, `CLEAR_ALL`), `session_id`, `category_counts`, `ttl_sec`, `purged_count`, and sanitized `meta`. Raw PHI keys and values are strictly blocked and scrubbed.
