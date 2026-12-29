"""
app.py: Live FastAPI web server + Clinical ASR & Template Workstation UI.

Run locally ($0):
    python app.py
    -> Open http://127.0.0.1:8000 (or http://<LAN_IP>:8000 for teammates on same Wi-Fi)
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import socket
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from infer import TranscriberEngine, discover_doctors
from pipeline.audio_probe import classify_lane
from pipeline.api_auth import (
    ApiClient,
    get_max_upload_bytes,
    is_api_key_required,
    require_api_client,
)
from pipeline.docx_renderer import render_docx_bytes, render_txt
from pipeline.job_queue import InMemoryJobQueue, JobRecord, QueueFullError
from pipeline.usage_meter import create_default_usage_meter, record_completed_job
from pipeline.lexicon import DEFAULT_LEXICON_PATH, load_medical_lexicon
from pipeline.normalize import parse_audio_filename_metadata
from pipeline.phi_vault import PhiAuditLogger, PhiVault
from pipeline.prior_docs import PriorDocStore, detect_macros_and_references
from pipeline.structurer import DEFAULT_BEDROCK_MODEL, structure_clinical_transcript
from pipeline.term_repair import proofread_transcript, repair_flagged_medical_terms
from pipeline.templates_registry import (
    DOCTOR_SIGNATURES,
    TEMPLATES_DIR,
    _cached_introspect,
    _slugify_key,
    discover_templates,
    list_templates,
    scrub_docx_template_bytes,
)
from pipeline.validator import validate_structured_document

STATIC_DIR = Path(__file__).resolve().parent / "static"
logger = logging.getLogger(__name__)
GENERATED_DIR = Path(__file__).resolve().parent / "generated_docs"
ALLOWED_EXTS = {".wav", ".m4a", ".mp3", ".ogg", ".flac", ".webm", ".mp4", ".dss"}
ALLOWED_PRIOR_EXTS = {".docx", ".txt"}
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
GENERATED_TTL_MINUTES = float(os.environ.get("SCRIBIN_ARTIFACT_TTL_MIN", "60"))

BEDROCK_MODEL_OPTIONS = [
    {"id": "us.anthropic.claude-sonnet-5-5", "label": "Claude Sonnet 5.5"},
]

def _purge_expired_generated(max_age_minutes: float = GENERATED_TTL_MINUTES) -> int:
    if max_age_minutes <= 0 or not GENERATED_DIR.is_dir():
        return 0
    cutoff = time.time() - (max_age_minutes * 60.0)
    removed = 0
    for p in list(GENERATED_DIR.rglob("*")):
        if p.is_file():
            try:
                if p.stat().st_mtime < cutoff:
                    p.unlink()
                    removed += 1
            except OSError:
                pass
    for d in sorted(GENERATED_DIR.iterdir(), reverse=True):
        if d.is_dir():
            try:
                if not any(d.iterdir()):
                    d.rmdir()
            except OSError:
                pass
    return removed


def _client_gen_dir(client: ApiClient) -> Path:
    if client.is_local_dev:
        return GENERATED_DIR
    return GENERATED_DIR / client.tenant_slug


def _get_prior_store(client: ApiClient) -> PriorDocStore:
    if client.is_local_dev:
        return prior_store
    return PriorDocStore(prior_store.store_dir / "_clients" / client.tenant_slug)


async def _read_upload_capped(file: UploadFile, max_bytes: int, label: str = "file") -> bytes:
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        limit_mb = round(max_bytes / (1024 * 1024), 2)
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded {label} exceeds maximum allowed size ({limit_mb} MB).",
        )
    return data


async def _stream_upload_to_tempfile(
    file: UploadFile,
    suffix: str,
    max_bytes: int,
    label: str = "audio file",
) -> tuple[str, int]:
    """Stream an upload in 1 MB chunks straight to a private temp file (avoids buffering 50 MB in RAM)."""
    tmp_dir_raw = os.environ.get("SCRIBIN_UPLOAD_TMP_DIR", "").strip()
    tmp_dir: Optional[str] = None
    if tmp_dir_raw:
        Path(tmp_dir_raw).mkdir(parents=True, exist_ok=True)
        tmp_dir = tmp_dir_raw
    chunk_size = 1024 * 1024
    total = 0
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=tmp_dir) as tmp:
            tmp_path = tmp.name
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    limit_mb = round(max_bytes / (1024 * 1024), 2)
                    raise HTTPException(
                        status_code=413,
                        detail=f"Uploaded {label} exceeds maximum allowed size ({limit_mb} MB).",
                    )
                tmp.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail=f"Uploaded {label} is empty.")
        return tmp_path, total
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _log_api_event(client: ApiClient, endpoint: str, method: str = "POST", status: str = "ok") -> None:
    try:
        phi_vault.audit_logger.log_event(
            "API_REQUEST",
            client.client_id,
            meta={"endpoint": endpoint, "method": method, "status": status},
        )
    except Exception:
        pass


def _cleanup_expired_session_artifacts() -> Dict[str, int]:
    gen_removed = _purge_expired_generated()
    prior_removed = prior_store.purge_expired(GENERATED_TTL_MINUTES)
    clients_root = prior_store.store_dir / "_clients"
    if clients_root.is_dir():
        for sub in list(clients_root.iterdir()):
            if sub.is_dir():
                prior_removed += PriorDocStore(sub).purge_expired(GENERATED_TTL_MINUTES)
    phi_removed = phi_vault.purge_expired()
    jobs_removed = job_queue.purge_expired(GENERATED_TTL_MINUTES)
    if (gen_removed + prior_removed + jobs_removed) > 0 and phi_removed == 0:
        phi_vault.audit_logger.log_event(
            "PURGE_EXPIRED",
            "SESSION_ARTIFACTS",
            purged_count=gen_removed + prior_removed + jobs_removed,
            meta={"source": "cleanup_expired"},
        )
    return {
        "generated": gen_removed,
        "prior_docs": prior_removed,
        "phi_sessions": phi_removed,
        "jobs": jobs_removed,
    }


def _clinician_display_name(doctor_id: str) -> str:
    did = doctor_id.strip()
    m = re.match(r"^(DC-\d+|GENERAL)(.*)$", did, re.I)
    base_id = m.group(1).upper() if m else did
    suffix = (m.group(2) or "").lstrip("_").strip() if m else ""
    if base_id == "GENERAL":
        if suffix:
            pretty = suffix.replace("_", " ").replace("dora", "DoRA").replace("lora", "LoRA")
            return f"GENERAL ({pretty}) — Multi-Doctor Clinical (6 Doctors)"
        return "GENERAL — Multi-Doctor Clinical (6 Doctors)"
    tag = ""
    if suffix:
        pretty = suffix.replace("_", " ").replace("dora", "DoRA").replace("lora", "LoRA")
        tag = f" ({pretty})"
    sig = DOCTOR_SIGNATURES.get(base_id)
    if sig and sig.name_line and sig.name_line != "Attending Physician":
        return f"{base_id}{tag} — {sig.name_line}"
    if base_id == "DC-22248":
        return f"DC-22248{tag} — Clinic Physician"
    return f"{base_id}{tag}"


def _doctor_variant_rank(doc: Dict[str, Any]) -> tuple:
    did = str(doc.get("doctor_id", ""))
    backends = set(doc.get("backends", []))
    backend_score = 3 if "ct2" in backends else (2 if "merged" in backends else 1)
    v_match = re.search(r"_v(\d+)(?:_|$)", did, re.I)
    if "backup" in did.lower():
        version_score = (0, 0)
    elif did == "GENERAL":
        version_score = (10, 0)
    elif did.upper().startswith("GENERAL_") and v_match:
        version_num = int(v_match.group(1))
        sub = 2 if "dora" in did.lower() else 1
        version_score = (10 + version_num, sub)
    elif v_match:
        version_num = int(v_match.group(1))
        sub = 2 if "dora" in did.lower() else 1
        version_score = (4 + version_num, sub)
    elif did.endswith("_clean_v2"):
        version_score = (5, 0)
    elif "_" not in did.replace("DC-", "", 1):
        version_score = (3, 0)
    elif did.endswith("_dora"):
        version_score = (2, 0)
    else:
        version_score = (1, 0)
    return (version_score, backend_score)


def _enrich_and_dedupe_doctors(doctors: List[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    best_by_base: Dict[str, Dict[str, Any]] = {}
    enriched: List[Dict[str, Any]] = []
    for doc in doctors:
        did = str(doc.get("doctor_id", ""))
        m = re.match(r"^(DC-\d+|GENERAL)(?=$|[^A-Za-z0-9])", did, re.I)
        base_id = m.group(1).upper() if m else did
        entry = {
            **doc,
            "base_doctor_id": base_id,
            "display_name": _clinician_display_name(did),
            "recommended": False,
        }
        enriched.append(entry)
        prev = best_by_base.get(base_id)
        if prev is None or _doctor_variant_rank(entry) > _doctor_variant_rank(prev):
            best_by_base[base_id] = entry

    recommended_ids = {v["doctor_id"] for v in best_by_base.values()}
    ui_doctors: List[Dict[str, Any]] = []
    for entry in enriched:
        if entry["doctor_id"] in recommended_ids:
            entry["recommended"] = True
            ui_doctors.append(entry)

    ui_doctors.sort(key=lambda d: (0 if d["base_doctor_id"] == "GENERAL" else 1, d["base_doctor_id"]))
    return enriched, ui_doctors


def _assert_no_accidental_fake_in_prod() -> None:
    """Block SCRIBIN_FAKE_WORKER/SCRIBIN_FAKE_LLM when API auth is enabled unless explicitly overridden."""
    if not is_api_key_required():
        return
    if os.environ.get("SCRIBIN_ALLOW_FAKE_IN_PROD", "").strip().lower() in ("1", "true", "yes"):
        return
    fake_worker = os.environ.get("SCRIBIN_FAKE_WORKER", "").strip().lower() in ("1", "true", "yes")
    fake_llm = os.environ.get("SCRIBIN_FAKE_LLM", "").strip().lower() in ("1", "true", "yes")
    if fake_worker or fake_llm:
        flags = [name for name, on in (("SCRIBIN_FAKE_WORKER", fake_worker), ("SCRIBIN_FAKE_LLM", fake_llm)) if on]
        raise RuntimeError(
            f"Refusing to start with {', '.join(flags)}=true while SCRIBIN_REQUIRE_API_KEY=true. "
            "Disable fake flags in production (or set SCRIBIN_ALLOW_FAKE_IN_PROD=true for tests only)."
        )


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    _assert_no_accidental_fake_in_prod()
    _cleanup_expired_session_artifacts()
    job_queue.start()
    try:
        yield
    finally:
        job_queue.stop()


app = FastAPI(title="ScribinAI Medical ASR Workstation", version="2.0.0", lifespan=_lifespan)

# Explicit opt-in CORS only (disabled by default for server-to-server US client backends)
_cors_raw = os.environ.get("SCRIBIN_CORS_ORIGINS", "").strip()
if _cors_raw:
    _cors_origins = [o.strip() for o in _cors_raw.split(",") if o.strip()]
    if "*" in _cors_origins and is_api_key_required():
        raise RuntimeError("Wildcard CORS '*' is forbidden when SCRIBIN_REQUIRE_API_KEY=true.")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "X-API-Key", "Content-Type"],
    )


@app.middleware("http")
async def _security_headers_middleware(request: Request, call_next):
    resp = await call_next(request)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    resp.headers.setdefault("Permissions-Policy", "camera=(), geolocation=(), microphone=(self)")
    if request.url.path.startswith(("/api/", "/v1/")):
        resp.headers["Cache-Control"] = "no-store"
        resp.headers["Pragma"] = "no-cache"
        if resp.status_code in (401, 403, 404, 429):
            try:
                phi_vault.audit_logger.log_event(
                    "API_ACCESS_DENIED",
                    "auth_guard",
                    meta={
                        "endpoint": request.url.path,
                        "method": request.method,
                        "status_code": resp.status_code,
                    },
                )
            except Exception:
                pass
    if os.environ.get("SCRIBIN_ENABLE_HSTS", "").strip().lower() in ("1", "true", "yes"):
        resp.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return resp
engine = TranscriberEngine(models_root="models")
prior_store = PriorDocStore()
phi_audit_logger = PhiAuditLogger()
phi_vault = PhiVault(
    default_ttl_sec=GENERATED_TTL_MINUTES * 60.0 if GENERATED_TTL_MINUTES > 0 else 3600.0,
    audit_logger=phi_audit_logger,
)


def _decode_mode_to_opts(decode_mode: str) -> tuple[Optional[int], bool]:
    mode = (decode_mode or "accurate").strip().lower()
    if mode == "fast":
        return 1, False
    if mode == "balanced":
        return 2, True
    return None, True


def _run_stage_a_job(job: JobRecord) -> Dict[str, Any]:
    if not job.audio_path:
        raise FileNotFoundError("Staged audio file missing for job.")
    p = job.params or {}
    beam_size, use_wt = _decode_mode_to_opts(str(p.get("decode_mode", "accurate")))
    result = engine.transcribe_file(
        job.audio_path,
        doctor_id=job.doctor_id,
        apply_postprocess=bool(p.get("apply_postprocess", True)),
        rewrite_commands=bool(p.get("rewrite_commands", True)),
        normalize_dates=bool(p.get("normalize_dates", True)),
        apply_lexicon=bool(p.get("apply_lexicon", True)),
        allow_base_fallback=bool(p.get("allow_base_fallback", False)),
        beam_size=beam_size,
        word_timestamps=use_wt,
    )
    result["filename"] = job.filename
    result["filename_meta"] = parse_audio_filename_metadata(job.filename or "")
    result["detected_references"] = detect_macros_and_references(result.get("clean_text", ""))
    return result


def _run_stage_b_job(job: JobRecord, stage_a_result: Dict[str, Any]) -> Dict[str, Any]:
    sb = job.stage_b_params or {}
    transcript = str(stage_a_result.get("clean_text") or "")
    out: Dict[str, Any] = {}
    client = ApiClient(client_id=job.client_id)
    patient_meta = sb.get("patient_meta") or {}
    if not isinstance(patient_meta, dict):
        patient_meta = {}

    if sb.get("run_smart_review"):
        sr_mode = str(sb.get("smart_review_mode") or "apply_patches").strip().lower()
        try:
            sr = proofread_transcript(
                transcript,
                patient_meta=patient_meta,
                phi_vault=phi_vault,
                bedrock_model_id=sb.get("smart_review_model_id") or "us.anthropic.claude-sonnet-5-5",
                profile_name=os.environ.get("AWS_PROFILE") or None,
                min_confidence=0.70,
                mode=sr_mode,
                include_medical=True,
                low_conf_spans=stage_a_result.get("low_conf_spans") or [],
                asr_review_flags=stage_a_result.get("review_flags") or [],
                n_best_hypotheses=stage_a_result.get("n_best_segments") or [],
            )
            out["smart_review"] = sr
            if sr.get("mode") == "apply_patches" and sr.get("repaired_text"):
                transcript = str(sr["repaired_text"])
        except Exception as exc:
            safe_err = phi_vault.sanitize_error(exc)
            logger.warning("Auto Smart Review failed (returning Stage A transcript cleanly): %s", safe_err)
            out["smart_review_error"] = safe_err

    template_id = str(sb.get("template_id") or "").strip()
    if template_id:
        tenant_prior = _get_prior_store(client)
        phi_sid = phi_vault.create_session()
        try:
            if patient_meta:
                phi_vault.redact_text(phi_sid, "", patient_meta=patient_meta)
            structured = structure_clinical_transcript(
                transcript,
                template_id,
                patient_meta=patient_meta,
                prior_store=tenant_prior,
                apply_template_defaults=bool(sb.get("apply_template_defaults", True)),
                bedrock_model_id=sb.get("structurer_model_id") or DEFAULT_BEDROCK_MODEL,
                use_bedrock=True,
                profile_name=os.environ.get("AWS_PROFILE") or None,
                doctor_id=job.doctor_id,
                templates_dir=TEMPLATES_DIR,
                low_conf_spans=stage_a_result.get("low_conf_spans") or [],
                asr_review_flags=stage_a_result.get("review_flags") or [],
                phi_vault=phi_vault,
                phi_session_id=phi_sid,
            )
            validation = validate_structured_document(
                structured,
                transcript,
                templates_dir=TEMPLATES_DIR,
                low_conf_spans=stage_a_result.get("low_conf_spans") or [],
            )
            docx_bytes = render_docx_bytes(structured, doctor_id=job.doctor_id, templates_dir=TEMPLATES_DIR)
            txt_str = render_txt(structured, doctor_id=job.doctor_id, templates_dir=TEMPLATES_DIR)
        finally:
            phi_vault.purge_session(phi_sid)

        doc_id = f"doc_{uuid.uuid4().hex[:12]}"
        out_dir = _client_gen_dir(client)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{doc_id}.docx").write_bytes(docx_bytes)
        (out_dir / f"{doc_id}.txt").write_text(txt_str, encoding="utf-8")
        out["document"] = {
            "doc_id": doc_id,
            "structured": structured.to_dict(),
            "validation": validation,
            "bedrock_fallback_used": bool(getattr(structured, "bedrock_error", "")),
            "bedrock_error": getattr(structured, "bedrock_error", "") or "",
            "rendered_txt": txt_str,
            "docx_download_url": f"/api/download/{doc_id}?fmt=docx",
            "txt_download_url": f"/api/download/{doc_id}?fmt=txt",
        }
    return out


usage_meter = create_default_usage_meter()


def _on_job_done_meter(job: JobRecord, result: Dict[str, Any]) -> None:
    record_completed_job(
        usage_meter,
        job_id=job.job_id,
        tenant_slug=job.tenant_slug,
        doctor_id=job.doctor_id,
        status="done",
        header_duration_sec=job.duration_sec,
        result=result,
        stage_b_used=bool(job.stage_b_params),
    )


job_queue = InMemoryJobQueue(
    stage_a_runner=_run_stage_a_job,
    stage_b_runner=_run_stage_b_job,
    error_sanitizer=phi_vault.sanitize_error,
    on_job_done=_on_job_done_meter,
)


class GenerateDocumentRequest(BaseModel):
    transcript: str
    template_id: str = "connecticut_followup_tel"
    doctor_id: str = "GENERAL_v2"
    patient_meta: Dict[str, str] = Field(default_factory=dict)
    explicit_prior_doc_id: Optional[str] = None
    apply_template_defaults: bool = True
    bedrock_model_id: str = DEFAULT_BEDROCK_MODEL
    use_bedrock: bool = True
    asr_review_flags: List[Dict[str, Any]] = Field(default_factory=list)
    low_conf_spans: List[Dict[str, Any]] = Field(default_factory=list)


class RepairTermsRequest(BaseModel):
    transcript: str
    low_conf_spans: List[Dict[str, Any]] = Field(default_factory=list)
    asr_review_flags: List[Dict[str, Any]] = Field(default_factory=list)
    n_best_hypotheses: List[Dict[str, Any]] = Field(default_factory=list)
    patient_meta: Dict[str, str] = Field(default_factory=dict)
    bedrock_model_id: Optional[str] = "us.anthropic.claude-sonnet-5-5"
    min_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    require_baa_ack: bool = False
    mode: str = "suggest"
    context_window: int = 1
    scope: str = "flagged"


class ProofreadTranscriptRequest(BaseModel):
    transcript: str
    low_conf_spans: List[Dict[str, Any]] = Field(default_factory=list)
    asr_review_flags: List[Dict[str, Any]] = Field(default_factory=list)
    n_best_hypotheses: List[Dict[str, Any]] = Field(default_factory=list)
    patient_meta: Dict[str, str] = Field(default_factory=dict)
    bedrock_model_id: Optional[str] = "us.anthropic.claude-sonnet-5-5"
    min_confidence: float = Field(default=0.70, ge=0.0, le=1.0)
    require_baa_ack: bool = False
    include_medical: bool = True
    mode: str = "apply_patches"


def _get_lan_ip() -> str:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        return ip
    except Exception:
        return "127.0.0.1"


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    if is_api_key_required():
        return {"status": "ok"}

    import torch

    doctors = discover_doctors(engine.models_root)
    enriched_doctors, ui_doctors = _enrich_and_dedupe_doctors(doctors)
    lex = load_medical_lexicon(str(DEFAULT_LEXICON_PATH))
    default_doc = (
        ui_doctors[0]["doctor_id"]
        if ui_doctors
        else (enriched_doctors[0]["doctor_id"] if enriched_doctors else "GENERAL_v2")
    )
    return {
        "status": "ok",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "cuda_available": bool(torch.cuda.is_available()),
        "doctors": enriched_doctors,
        "ui_doctors": ui_doctors,
        "default_doctor": default_doc,
        "templates": list_templates(TEMPLATES_DIR),
        "bedrock_models": BEDROCK_MODEL_OPTIONS,
        "lexicon_loaded": bool(lex.get("single_terms")),
        "lexicon_terms": len(lex.get("single_terms", {})),
        "prior_docs_count": len(prior_store.docs),
        "artifact_ttl_minutes": GENERATED_TTL_MINUTES,
    }


@app.post("/api/transcribe")
async def transcribe_endpoint(
    file: UploadFile = File(...),
    doctor_id: str = Form("GENERAL_v2"),
    apply_postprocess: bool = Form(True),
    rewrite_commands: bool = Form(True),
    normalize_dates: bool = Form(True),
    apply_lexicon: bool = Form(True),
    allow_base_fallback: bool = Form(False),
    decode_mode: str = Form("accurate"),
    client: ApiClient = Depends(require_api_client),
):
    eff_doctor = doctor_id.strip() or "GENERAL_v2"
    client.check_doctor_allowed(eff_doctor)
    suffix = Path(file.filename or "recording.webm").suffix.lower() or ".webm"
    if suffix == ".ds2":
        raise HTTPException(
            status_code=400,
            detail="Proprietary .ds2 (Olympus DSS Pro) is not supported by standard ffmpeg. Please export to .wav, .m4a, or .dss via Olympus ODMS or Express Scribe first.",
        )
    if suffix not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format '{suffix}'. Allowed: {sorted(ALLOWED_EXTS)}",
        )

    max_audio_bytes = get_max_upload_bytes("SCRIBIN_MAX_AUDIO_UPLOAD_MB", 50.0)
    tmp_path: Optional[str] = None
    try:
        tmp_path, _size_bytes = await _stream_upload_to_tempfile(file, suffix, max_audio_bytes, label="audio file")
        beam_size, use_wt = _decode_mode_to_opts(decode_mode)
        result = await asyncio.to_thread(
            engine.transcribe_file,
            tmp_path,
            doctor_id=eff_doctor,
            apply_postprocess=apply_postprocess,
            rewrite_commands=rewrite_commands,
            normalize_dates=normalize_dates,
            apply_lexicon=apply_lexicon,
            allow_base_fallback=allow_base_fallback,
            beam_size=beam_size,
            word_timestamps=use_wt,
        )
        result["filename"] = file.filename or f"mic_recording{suffix}"
        result["filename_meta"] = parse_audio_filename_metadata(file.filename or "")
        result["detected_references"] = detect_macros_and_references(result.get("clean_text", ""))
        _log_api_event(client, "/api/transcribe", "POST", "ok")
        return result
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=phi_vault.sanitize_error(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {phi_vault.sanitize_error(exc)}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@app.get("/v1/jobs/metrics")
def job_queue_metrics(client: ApiClient = Depends(require_api_client)):
    """Zero-PHI queue and worker metrics endpoint."""
    _log_api_event(client, "/v1/jobs/metrics", "GET", "ok")
    return job_queue.metrics()


@app.post("/v1/jobs", status_code=202)
async def create_transcription_job(
    file: UploadFile = File(...),
    doctor_id: str = Form("GENERAL_v2"),
    apply_postprocess: bool = Form(True),
    rewrite_commands: bool = Form(True),
    normalize_dates: bool = Form(True),
    apply_lexicon: bool = Form(True),
    allow_base_fallback: bool = Form(False),
    decode_mode: str = Form("accurate"),
    lane: str = Form("auto"),
    template_id: str = Form(""),
    run_smart_review: bool = Form(True),
    smart_review_mode: str = Form("apply_patches"),
    apply_template_defaults: bool = Form(True),
    patient_meta: str = Form("{}"),
    client: ApiClient = Depends(require_api_client),
):
    eff_doctor = doctor_id.strip() or "GENERAL_v2"
    client.check_doctor_allowed(eff_doctor)
    suffix = Path(file.filename or "recording.webm").suffix.lower() or ".webm"
    if suffix == ".ds2":
        raise HTTPException(
            status_code=400,
            detail="Proprietary .ds2 (Olympus DSS Pro) is not supported by standard ffmpeg. Please export to .wav, .m4a, or .dss via Olympus ODMS or Express Scribe first.",
        )
    if suffix not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format '{suffix}'. Allowed: {sorted(ALLOWED_EXTS)}",
        )

    parsed_meta: Dict[str, Any] = {}
    if patient_meta and patient_meta.strip():
        try:
            loaded_meta = json.loads(patient_meta)
            if isinstance(loaded_meta, dict):
                parsed_meta = loaded_meta
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="patient_meta must be valid JSON object.") from exc

    max_audio_bytes = get_max_upload_bytes("SCRIBIN_MAX_AUDIO_UPLOAD_MB", 50.0)
    tmp_path, size_bytes = await _stream_upload_to_tempfile(file, suffix, max_audio_bytes, label="audio file")
    job_lane, duration_sec, lane_reason = await asyncio.to_thread(
        classify_lane,
        tmp_path,
        size_bytes,
        lane,
    )

    sr_mode = (smart_review_mode or "apply_patches").strip().lower()
    if sr_mode not in ("apply_patches", "suggest"):
        raise HTTPException(status_code=400, detail="smart_review_mode must be 'apply_patches' or 'suggest'.")

    stage_b_params: Optional[Dict[str, Any]] = None
    if template_id.strip() or run_smart_review:
        stage_b_params = {
            "template_id": template_id.strip(),
            "run_smart_review": bool(run_smart_review),
            "smart_review_mode": sr_mode,
            "apply_template_defaults": bool(apply_template_defaults),
            "patient_meta": parsed_meta,
            "smart_review_model_id": "us.anthropic.claude-sonnet-5-5",
            "structurer_model_id": DEFAULT_BEDROCK_MODEL,
        }

    try:
        job = job_queue.submit(
            tenant_slug=client.tenant_slug,
            client_id=client.client_id,
            doctor_id=eff_doctor,
            lane=job_lane,
            filename=file.filename or f"mic_recording{suffix}",
            audio_path=tmp_path,
            size_bytes=size_bytes,
            duration_sec=duration_sec,
            lane_reason=lane_reason,
            params={
                "apply_postprocess": apply_postprocess,
                "rewrite_commands": rewrite_commands,
                "normalize_dates": normalize_dates,
                "apply_lexicon": apply_lexicon,
                "allow_base_fallback": allow_base_fallback,
                "decode_mode": decode_mode,
            },
            stage_b_params=stage_b_params,
        )
    except QueueFullError as exc:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        return JSONResponse(
            status_code=503,
            content={"detail": str(exc)},
            headers={"Retry-After": "5"},
        )

    status_info = job_queue.get_status(job.job_id, client.tenant_slug) or {}
    _log_api_event(client, "/v1/jobs", "POST", "queued")
    return {
        "job_id": job.job_id,
        "status": "queued",
        "lane": job.lane,
        "lane_reason": job.lane_reason,
        "duration_sec": job.duration_sec,
        "queue_position": status_info.get("queue_position", 1),
        "status_url": f"/v1/jobs/{job.job_id}",
        "events_url": f"/v1/jobs/{job.job_id}/events",
        "result_url": f"/v1/jobs/{job.job_id}/result",
    }


@app.get("/v1/jobs/{job_id}")
def get_job_status(job_id: str, client: ApiClient = Depends(require_api_client)):
    if not SAFE_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="Invalid job ID.")
    status = job_queue.get_status(job_id, client.tenant_slug)
    if status is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return status


@app.get("/v1/jobs/{job_id}/result")
def get_job_result(job_id: str, client: ApiClient = Depends(require_api_client)):
    if not SAFE_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="Invalid job ID.")
    res = job_queue.get_result(job_id, client.tenant_slug)
    if res is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    state, payload = res
    if state == "done":
        _log_api_event(client, "/v1/jobs/result", "GET", "ok")
        return payload
    if state == "failed":
        return JSONResponse(status_code=500, content={"detail": f"Transcription failed: {payload}"})
    if state == "cancelled":
        return JSONResponse(status_code=410, content={"detail": "Job was cancelled."})
    return JSONResponse(status_code=202, content=payload)


@app.get("/v1/jobs/{job_id}/events")
async def stream_job_events(job_id: str, request: Request, client: ApiClient = Depends(require_api_client)):
    if not SAFE_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="Invalid job ID.")
    sub = job_queue.subscribe(job_id, client.tenant_slug)
    if sub is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    q, initial = sub

    async def _event_gen():
        try:
            for item in initial:
                yield f"event: status\ndata: {json.dumps(item)}\n\n"
                if item.get("status") in ("done", "failed", "cancelled"):
                    return
            while True:
                if await request.is_disconnected():
                    break
                try:
                    item = await asyncio.wait_for(q.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if item is None:
                    break
                yield f"event: status\ndata: {json.dumps(item)}\n\n"
                if item.get("status") in ("done", "failed", "cancelled"):
                    break
        finally:
            job_queue.unsubscribe(job_id, q)

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.delete("/v1/jobs/{job_id}")
def delete_job(job_id: str, client: ApiClient = Depends(require_api_client)):
    if not SAFE_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="Invalid job ID.")
    ok = job_queue.delete(job_id, client.tenant_slug)
    if ok is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    _log_api_event(client, "/v1/jobs", "DELETE", "ok")
    return {"status": "deleted", "job_id": job_id}


@app.post("/api/templates/upload")
async def upload_template(
    file: UploadFile = File(...),
    client: ApiClient = Depends(require_api_client),
):
    allow_shared = os.environ.get("SCRIBIN_ALLOW_CLIENT_TEMPLATE_UPLOAD", "").strip().lower() in ("1", "true", "yes")
    if not client.is_local_dev and not allow_shared:
        raise HTTPException(
            status_code=403,
            detail="Shared template uploads are disabled for multi-tenant API clients to prevent cross-tenant overwrite.",
        )
    suffix = Path(file.filename or "").suffix.lower()
    if suffix != ".docx":
        raise HTTPException(status_code=400, detail="Custom templates must be uploaded as .docx files.")
    max_doc_bytes = get_max_upload_bytes("SCRIBIN_MAX_DOC_UPLOAD_MB", 10.0)
    data = await _read_upload_capped(file, max_doc_bytes, label="template file")
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded template file is empty.")

    TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9 ._\-]", "_", Path(file.filename or "custom_template.docx").name)
    cleaned_bytes, scrub_notes = scrub_docx_template_bytes(data)
    target = TEMPLATES_DIR / safe_name
    target.write_bytes(cleaned_bytes)
    _cached_introspect.cache_clear()

    s3_synced = False
    s3_bucket = os.environ.get("SCRIBIN_TEMPLATES_S3_BUCKET", "").strip()
    if s3_bucket:
        s3_prefix = os.environ.get("SCRIBIN_TEMPLATES_S3_PREFIX", "templates").strip().strip("/")
        s3_key = f"{s3_prefix}/{safe_name}" if s3_prefix else safe_name
        try:
            import boto3

            boto3.client("s3").put_object(
                Bucket=s3_bucket,
                Key=s3_key,
                Body=cleaned_bytes,
                ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
            s3_synced = True
        except Exception:
            s3_synced = False

    reg = discover_templates(TEMPLATES_DIR)
    target_id = _slugify_key(target.stem)
    matched = next((s for s in reg.values() if s.filename.lower() == safe_name.lower()), reg.get(target_id))
    _log_api_event(client, "/api/templates/upload", "POST", "ok")
    return {
        "status": "uploaded",
        "template_id": matched.template_id if matched else target_id,
        "display_name": matched.display_name if matched else target.stem,
        "sections": matched.sections if matched else [],
        "scrub_notes": scrub_notes,
        "s3_synced": s3_synced,
        "templates": list_templates(TEMPLATES_DIR),
    }


@app.post("/api/prior-docs/upload")
async def upload_prior_doc(
    file: UploadFile = File(...),
    doc_id: str = Form(""),
    client: ApiClient = Depends(require_api_client),
):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_PRIOR_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported prior document format '{suffix}'. Use .docx or .txt.")

    max_doc_bytes = get_max_upload_bytes("SCRIBIN_MAX_DOC_UPLOAD_MB", 10.0)
    data = await _read_upload_capped(file, max_doc_bytes, label="prior document")
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded prior document is empty.")

    _cleanup_expired_session_artifacts()
    tenant_prior = _get_prior_store(client)
    tenant_prior.store_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9._\-]", "_", Path(file.filename or f"prior{suffix}").name)
    saved_path = tenant_prior.store_dir / safe_name
    saved_path.write_bytes(data)

    parsed = tenant_prior.add_file(saved_path, doc_id=doc_id.strip() or None)
    _log_api_event(client, "/api/prior-docs/upload", "POST", "ok")
    return {
        "status": "indexed",
        "doc": parsed.to_dict(),
        "total_prior_docs": len(tenant_prior.docs),
    }


@app.get("/api/prior-docs/search")
def search_prior_docs(
    doc_id: Optional[str] = Query(None),
    record_number: Optional[str] = Query(None),
    patient_name: Optional[str] = Query(None),
    visit_date: Optional[str] = Query(None),
    client: ApiClient = Depends(require_api_client),
):
    tenant_prior = _get_prior_store(client)
    hits = tenant_prior.search(
        doc_id=doc_id,
        record_number=record_number,
        patient_name=patient_name,
        visit_date=visit_date,
    )
    _log_api_event(client, "/api/prior-docs/search", "GET", "ok")
    return {"count": len(hits), "documents": [h.to_dict() for h in hits]}


@app.post("/api/generate-document")
def generate_document(
    req: GenerateDocumentRequest,
    client: ApiClient = Depends(require_api_client),
):
    client.check_doctor_allowed(req.doctor_id)
    if not req.transcript.strip():
        raise HTTPException(status_code=400, detail="Transcript text is empty.")

    _cleanup_expired_session_artifacts()
    tenant_prior = _get_prior_store(client)
    phi_sid = phi_vault.create_session()
    try:
        # Pre-seed patient_meta values into vault so even early-stage errors scrub them
        if req.patient_meta:
            phi_vault.redact_text(phi_sid, "", patient_meta=req.patient_meta)
        structured = structure_clinical_transcript(
            req.transcript,
            req.template_id,
            patient_meta=req.patient_meta,
            prior_store=tenant_prior,
            explicit_prior_doc_id=req.explicit_prior_doc_id,
            apply_template_defaults=req.apply_template_defaults,
            bedrock_model_id=req.bedrock_model_id,
            use_bedrock=(req.use_bedrock and req.bedrock_model_id != "offline_fallback"),
            profile_name=os.environ.get("AWS_PROFILE") or None,
            doctor_id=req.doctor_id,
            templates_dir=TEMPLATES_DIR,
            low_conf_spans=req.low_conf_spans,
            asr_review_flags=req.asr_review_flags,
            phi_vault=phi_vault,
            phi_session_id=phi_sid,
        )
        validation = validate_structured_document(
            structured,
            req.transcript,
            templates_dir=TEMPLATES_DIR,
            low_conf_spans=req.low_conf_spans,
        )
        docx_bytes = render_docx_bytes(structured, doctor_id=req.doctor_id, templates_dir=TEMPLATES_DIR)
        txt_str = render_txt(structured, doctor_id=req.doctor_id, templates_dir=TEMPLATES_DIR)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=phi_vault.sanitize_error(exc, session_id=phi_sid)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=phi_vault.sanitize_error(exc, session_id=phi_sid)) from exc
    except Exception as exc:
        safe_err = phi_vault.sanitize_error(exc, session_id=phi_sid)
        raise HTTPException(status_code=500, detail=f"Document generation failed: {safe_err}") from exc
    finally:
        phi_vault.purge_session(phi_sid)

    doc_id = f"doc_{uuid.uuid4().hex[:12]}"
    out_dir = _client_gen_dir(client)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{doc_id}.docx").write_bytes(docx_bytes)
    (out_dir / f"{doc_id}.txt").write_text(txt_str, encoding="utf-8")
    _log_api_event(client, "/api/generate-document", "POST", "ok")

    bedrock_err = getattr(structured, "bedrock_error", "") or ""
    return {
        "doc_id": doc_id,
        "structured": structured.to_dict(),
        "validation": validation,
        "bedrock_fallback_used": bool(bedrock_err),
        "bedrock_error": bedrock_err,
        "rendered_txt": txt_str,
        "docx_download_url": f"/api/download/{doc_id}?fmt=docx",
        "txt_download_url": f"/api/download/{doc_id}?fmt=txt",
    }


@app.post("/api/repair-terms")
def repair_terms_endpoint(
    req: RepairTermsRequest,
    client: ApiClient = Depends(require_api_client),
):
    """HIPAA Minimum-Necessary repair: sends ONLY de-identified flagged sentences to AWS Bedrock."""
    if not req.transcript.strip():
        raise HTTPException(status_code=400, detail="Transcript text is empty.")
    try:
        if (req.bedrock_model_id or "").strip().lower() == "offline_fallback":
            raise ValueError("Select an active AWS Bedrock model; offline_fallback is not supported for LLM review.")
        res = repair_flagged_medical_terms(
            req.transcript,
            low_conf_spans=req.low_conf_spans,
            asr_review_flags=req.asr_review_flags,
            patient_meta=req.patient_meta,
            phi_vault=phi_vault,
            bedrock_model_id=req.bedrock_model_id,
            profile_name=os.environ.get("AWS_PROFILE") or None,
            min_confidence=req.min_confidence,
            require_baa_ack=req.require_baa_ack,
            mode=req.mode,
            context_window=req.context_window,
            n_best_hypotheses=req.n_best_hypotheses,
            scope=req.scope,
        )
        _log_api_event(client, "/api/repair-terms", "POST", "ok")
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=phi_vault.sanitize_error(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=403, detail=phi_vault.sanitize_error(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Term repair failed: {phi_vault.sanitize_error(exc)}") from exc


@app.post("/api/proofread-transcript")
def proofread_transcript_endpoint(
    req: ProofreadTranscriptRequest,
    client: ApiClient = Depends(require_api_client),
):
    """Full-transcript proofreading (PHI-redacted) via AWS Bedrock (defaults to mode='apply_patches' with safety gates)."""
    if not req.transcript.strip():
        raise HTTPException(status_code=400, detail="Transcript text is empty.")
    try:
        if (req.bedrock_model_id or "").strip().lower() == "offline_fallback":
            raise ValueError("Select an active AWS Bedrock model; offline_fallback is not supported for LLM review.")
        res = proofread_transcript(
            req.transcript,
            patient_meta=req.patient_meta,
            phi_vault=phi_vault,
            bedrock_model_id=req.bedrock_model_id,
            profile_name=os.environ.get("AWS_PROFILE") or None,
            min_confidence=req.min_confidence,
            require_baa_ack=req.require_baa_ack,
            mode=req.mode,
            include_medical=req.include_medical,
            low_conf_spans=req.low_conf_spans,
            asr_review_flags=req.asr_review_flags,
            n_best_hypotheses=req.n_best_hypotheses,
        )
        _log_api_event(client, "/api/proofread-transcript", "POST", "ok")
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=phi_vault.sanitize_error(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=403, detail=phi_vault.sanitize_error(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Proofread failed: {phi_vault.sanitize_error(exc)}") from exc


@app.delete("/api/session-artifacts")
def clear_session_artifacts(client: ApiClient = Depends(require_api_client)):
    """Delete calling client's generated draft documents and indexed prior notes (plus PHI vault sessions in local_dev)."""
    gen_deleted = 0
    target_gen_dir = _client_gen_dir(client)
    if target_gen_dir.is_dir():
        for p in list(target_gen_dir.iterdir()):
            if p.is_file():
                try:
                    p.unlink()
                    gen_deleted += 1
                except OSError:
                    pass
    prior_deleted = _get_prior_store(client).clear_all()
    phi_cleared = phi_vault.clear_all() if client.is_local_dev else 0
    phi_vault.audit_logger.log_event(
        "PURGE_EXPLICIT",
        client.client_id,
        purged_count=gen_deleted + prior_deleted + phi_cleared,
        meta={"source": "delete_session_artifacts", "status": "cleared"},
    )
    return {
        "status": "cleared",
        "deleted_generated": gen_deleted,
        "deleted_prior_docs": prior_deleted,
        "cleared_phi_sessions": phi_cleared,
        "ttl_minutes": GENERATED_TTL_MINUTES,
    }


@app.get("/api/download/{doc_id}")
def download_document(
    doc_id: str,
    fmt: str = Query("docx"),
    client: ApiClient = Depends(require_api_client),
):
    if not SAFE_ID_RE.match(doc_id):
        raise HTTPException(status_code=400, detail="Invalid document ID.")
    fmt_l = fmt.lower().strip()
    if fmt_l not in ("docx", "txt"):
        raise HTTPException(status_code=400, detail="Format must be 'docx' or 'txt'.")
    target_dir = _client_gen_dir(client).resolve()
    target = (target_dir / f"{doc_id}.{fmt_l}").resolve()
    if not target.is_relative_to(target_dir):
        raise HTTPException(status_code=400, detail="Invalid document path.")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Generated document not found.")
    _log_api_event(client, "/api/download", "GET", "ok")
    media_type = (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        if fmt_l == "docx"
        else "text/plain; charset=utf-8"
    )
    return Response(
        content=target.read_bytes(),
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{doc_id}.{fmt_l}"'},
    )


if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


if __name__ == "__main__":
    import uvicorn

    lan_ip = _get_lan_ip()
    print("\n" + "=" * 60)
    print("  ScribinAI Live Medical ASR & Template Workstation")
    print("  Local UI : http://127.0.0.1:8000")
    print(f"  LAN Share: http://{lan_ip}:8000  (same Wi-Fi teammates)")
    print("=" * 60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
