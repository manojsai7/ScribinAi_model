"""
pipeline/admin_console_core.py: Shared zero-PHI Admin API Console helpers.

Used by both:
  - `pipeline/internal_admin_router.py` (mounted on `app.py` at `/internal/admin/*`, private VPC only)
  - `admin_api_keys_app.py` (standalone localhost / fallback console)

Security guarantees:
  - Never persists or logs raw `sk_live_...` API keys (returned once at creation).
  - Never returns full SHA-256 digests in listing/detail payloads.
  - Atomic `chmod 0600` writes for `api_keys.json`.
  - Zero-PHI reading of `phi_audit.jsonl` and `SQLiteUsageMeter`.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import HTTPException
from pydantic import BaseModel, Field

from pipeline.api_auth import ApiClient, _parse_keys_raw, get_default_rate_limit_rpm
from pipeline.phi_vault import DEFAULT_AUDIT_LOG_PATH
from pipeline.usage_meter import DEFAULT_USAGE_DB_PATH, SQLiteUsageMeter
from scripts.create_api_key import generate_key_pair

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KEYS_FILE = ROOT / "outputs" / "local_admin_demo_keys.json"
CLINIC_GUIDE_PATH = ROOT / "docs" / "SCRIBINAI_CLINIC_API_INTEGRATION_GUIDE.md"
SAFE_KEY_ID_RE = re.compile(r"^[A-Za-z0-9._\-]{2,80}$")

# Per-1M token Bedrock pricing (USD) — mirrors pipeline/structurer.py
SONNET_PRICE_IN_1M = 3.30
SONNET_PRICE_OUT_1M = 16.50
HAIKU_PRICE_IN_1M = 0.11
HAIKU_PRICE_OUT_1M = 0.55

DEFAULT_AVAILABLE_MODELS = ["GENERAL_v2", "DC-22089_v4_dora"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def keys_file_path(*, require_explicit: bool = False) -> Path:
    raw = os.environ.get("SCRIBIN_API_KEYS_FILE", "").strip()
    if raw:
        return Path(raw)
    if require_explicit:
        raise HTTPException(
            status_code=503,
            detail="SCRIBIN_API_KEYS_FILE is not configured on the AI engine.",
        )
    return DEFAULT_KEYS_FILE


def usage_db_path() -> Path:
    raw = os.environ.get("SCRIBIN_USAGE_DB_PATH", "").strip()
    return Path(raw) if raw else DEFAULT_USAGE_DB_PATH


def audit_log_path() -> Path:
    raw = os.environ.get("SCRIBIN_AUDIT_LOG_PATH", "").strip()
    return Path(raw) if raw else DEFAULT_AUDIT_LOG_PATH


def available_models() -> List[str]:
    models = list(DEFAULT_AVAILABLE_MODELS)
    extra = os.environ.get("SCRIBIN_ADMIN_AVAILABLE_MODELS", "").strip()
    if extra:
        for item in extra.split(","):
            clean = item.strip()
            if clean and clean not in models and re.fullmatch(r"[A-Za-z0-9._\-]{1,80}", clean):
                models.append(clean)
    return models


def pricing_dict() -> Dict[str, float]:
    return {
        "sonnet_in_1m": SONNET_PRICE_IN_1M,
        "sonnet_out_1m": SONNET_PRICE_OUT_1M,
        "haiku_in_1m": HAIKU_PRICE_IN_1M,
        "haiku_out_1m": HAIKU_PRICE_OUT_1M,
    }


def load_file_records(*, require_explicit: bool = False) -> List[Dict[str, Any]]:
    path = keys_file_path(require_explicit=require_explicit)
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [dict(r) for r in raw if isinstance(r, dict)]
    if isinstance(raw, dict) and isinstance(raw.get("keys"), list):
        return [dict(r) for r in raw["keys"] if isinstance(r, dict)]
    raise HTTPException(status_code=500, detail="Unsupported keys JSON format.")


def load_env_records_readonly() -> List[Dict[str, Any]]:
    env_raw = os.environ.get("SCRIBIN_API_KEYS", "").strip()
    if not env_raw:
        return []
    default_rpm = get_default_rate_limit_rpm()
    parsed = _parse_keys_raw(env_raw, default_rpm)
    out: List[Dict[str, Any]] = []
    for kr in parsed:
        sha = kr.sha256_hex
        out.append(
            {
                "key_id": f"env_{sha[:12]}",
                "client_id": kr.client_id,
                "clinic_name": kr.client_id,
                "sha256": sha,
                "env": "live",
                "key_prefix": f"sha256:{sha[:6]}…{sha[-4:]}",
                "active": kr.active,
                "revoked": not kr.active,
                "rate_limit_rpm": kr.rate_limit_rpm,
                "allowed_doctors": sorted(kr.allowed_doctors) if kr.allowed_doctors is not None else [],
                "notes": "Managed inline in SCRIBIN_API_KEYS (.env)",
                "created_at": "",
                "last_used_at": "",
                "revoked_at": "",
                "source": "env",
                "mutable": False,
            }
        )
    return out


def save_file_records(records: List[Dict[str, Any]], *, require_explicit: bool = False) -> None:
    path = keys_file_path(require_explicit=require_explicit)
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned: List[Dict[str, Any]] = []
    for r in records:
        item = dict(r)
        item.pop("source", None)
        item.pop("mutable", None)
        cleaned.append(item)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cleaned, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def record_id(rec: Dict[str, Any]) -> str:
    explicit = str(rec.get("key_id") or "").strip()
    if explicit:
        return explicit
    sha = str(rec.get("sha256") or rec.get("key_hash") or "")
    return f"key_{sha[:12]}" if sha else ""


def estimate_cost_usd(sr_in: int, sr_out: int, st_in: int, st_out: int) -> float:
    return round(
        (sr_in * SONNET_PRICE_IN_1M + sr_out * SONNET_PRICE_OUT_1M + st_in * HAIKU_PRICE_IN_1M + st_out * HAIKU_PRICE_OUT_1M)
        / 1_000_000.0,
        4,
    )


def read_audit_entries(limit: int = 500) -> List[Dict[str, Any]]:
    path = audit_log_path()
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
    except OSError:
        return []
    tail = lines[-max(1, min(limit, 2000)) :]
    entries: List[Dict[str, Any]] = []
    for ln in reversed(tail):
        ln = ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                entries.append(obj)
        except json.JSONDecodeError:
            continue
    return entries


def latest_activity_by_client() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for entry in read_audit_entries(limit=1000):
        cid = str(entry.get("session_id") or "").strip()
        ts = str(entry.get("ts_utc") or "")
        if cid and ts and entry.get("event") == "API_REQUEST" and cid not in out:
            out[cid] = ts
    return out


def get_meter() -> Optional[SQLiteUsageMeter]:
    db_path = usage_db_path()
    if not db_path.is_file():
        return None
    try:
        return SQLiteUsageMeter(db_path)
    except Exception:
        return None


def public_record(
    rec: Dict[str, Any],
    meter: Optional[SQLiteUsageMeter],
    activity_map: Dict[str, str],
    *,
    source: str = "file",
    mutable: bool = True,
) -> Dict[str, Any]:
    cid = str(rec.get("client_id") or "").strip()
    tenant_slug = ApiClient(client_id=cid).tenant_slug if cid else ""
    usage: Dict[str, Any] = {
        "completed_jobs": 0,
        "audio_minutes": 0.0,
        "stage_b_jobs": 0,
        "smart_review_tokens_in": 0,
        "smart_review_tokens_out": 0,
        "structuring_tokens_in": 0,
        "structuring_tokens_out": 0,
    }
    if meter is not None and tenant_slug:
        try:
            usage = meter.summarize_tenant(tenant_slug)
        except Exception:
            pass
    sr_in = int(usage.get("smart_review_tokens_in", 0))
    sr_out = int(usage.get("smart_review_tokens_out", 0))
    st_in = int(usage.get("structuring_tokens_in", 0))
    st_out = int(usage.get("structuring_tokens_out", 0))
    sha = str(rec.get("sha256") or rec.get("key_hash") or "")
    key_prefix = str(rec.get("key_prefix") or (f"sha256:{sha[:6]}…{sha[-4:]}" if sha else "sk_••••"))
    active = bool(rec.get("active", True)) and not bool(rec.get("revoked", False))
    last_used = str(rec.get("last_used_at") or "") or activity_map.get(cid, "")
    return {
        "key_id": record_id(rec),
        "client_id": cid,
        "clinic_name": str(rec.get("clinic_name") or cid),
        "tenant_slug": tenant_slug,
        "env": str(rec.get("env") or "live"),
        "key_prefix": key_prefix,
        "active": active,
        "source": source,
        "mutable": mutable,
        "rate_limit_rpm": int(rec.get("rate_limit_rpm") if rec.get("rate_limit_rpm") is not None else 60),
        "allowed_doctors": list(rec.get("allowed_doctors") or []),
        "notes": str(rec.get("notes") or ""),
        "created_at": str(rec.get("created_at") or ""),
        "last_used_at": last_used,
        "revoked_at": str(rec.get("revoked_at") or ""),
        "usage": {
            "completed_jobs": int(usage.get("completed_jobs", 0)),
            "audio_minutes": float(usage.get("audio_minutes", 0.0)),
            "stage_b_jobs": int(usage.get("stage_b_jobs", 0)),
            "smart_review_tokens_in": sr_in,
            "smart_review_tokens_out": sr_out,
            "structuring_tokens_in": st_in,
            "structuring_tokens_out": st_out,
            "estimated_bedrock_usd": estimate_cost_usd(sr_in, sr_out, st_in, st_out),
        },
    }


def summarize_logs(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    event_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    ok_requests = 0
    denied_requests = 0
    phi_blocks = 0
    for e in entries:
        evt = str(e.get("event") or "")
        event_counts[evt] += 1
        meta = e.get("meta") if isinstance(e.get("meta"), dict) else {}
        sc = meta.get("status_code")
        if evt == "API_REQUEST":
            ok_requests += 1
            status_counts[str(sc or "200")] += 1
        elif evt == "API_ACCESS_DENIED":
            denied_requests += 1
            status_counts[str(sc or "401")] += 1
        elif evt == "BEDROCK_BLOCKED_PHI":
            phi_blocks += 1
    total_http = ok_requests + denied_requests
    fail_rate = round((denied_requests / total_http) * 100.0, 2) if total_http > 0 else 0.0
    return {
        "total_events": len(entries),
        "ok_requests": ok_requests,
        "denied_requests": denied_requests,
        "phi_blocks": phi_blocks,
        "failure_rate_pct": fail_rate,
        "event_breakdown": dict(event_counts),
        "status_breakdown": dict(status_counts),
    }


class CreateKeyRequest(BaseModel):
    client_id: str = Field(..., min_length=2, max_length=64)
    clinic_name: str = Field("", max_length=120)
    env: str = Field("live", pattern=r"^(live|test)$")
    rate_limit_rpm: int = Field(60, ge=0, le=10000)
    allowed_doctors: List[str] = Field(default_factory=list)
    notes: str = Field("", max_length=240)


class UpdateKeyRequest(BaseModel):
    clinic_name: Optional[str] = Field(None, max_length=120)
    rate_limit_rpm: Optional[int] = Field(None, ge=0, le=10000)
    allowed_doctors: Optional[List[str]] = None
    notes: Optional[str] = Field(None, max_length=240)


def list_api_keys_impl(
    q: str = "",
    status: str = "all",
    *,
    require_explicit_file: bool = False,
) -> Dict[str, Any]:
    file_recs = load_file_records(require_explicit=require_explicit_file)
    env_recs = load_env_records_readonly()
    meter = get_meter()
    activity = latest_activity_by_client()

    items: List[Dict[str, Any]] = [
        public_record(r, meter, activity, source="file", mutable=True) for r in file_recs
    ]
    file_shas = {str(r.get("sha256") or r.get("key_hash") or "") for r in file_recs}
    for er in env_recs:
        if er["sha256"] not in file_shas:
            items.append(public_record(er, meter, activity, source="env", mutable=False))

    all_count = len(items)
    active_count = sum(1 for it in items if it["active"])
    revoked_count = all_count - active_count
    env_count = sum(1 for it in items if it["source"] == "env")
    clinics_count = len({it["client_id"].lower() for it in items if it["client_id"]})

    ql = q.strip().lower()
    if ql:
        items = [
            it
            for it in items
            if ql in it["client_id"].lower()
            or ql in it["clinic_name"].lower()
            or ql in it["tenant_slug"].lower()
            or ql in it["notes"].lower()
            or ql in it["key_prefix"].lower()
        ]
    if status == "active":
        items = [it for it in items if it["active"]]
    elif status == "revoked":
        items = [it for it in items if not it["active"]]
    elif status == "env":
        items = [it for it in items if it["source"] == "env"]

    items.sort(key=lambda x: x["created_at"] or "", reverse=True)
    return {
        "keys": items,
        "summary": {
            "total": all_count,
            "active": active_count,
            "revoked": revoked_count,
            "env_managed": env_count,
            "clinics": clinics_count,
        },
    }


def create_api_key_impl(
    req: CreateKeyRequest,
    *,
    require_explicit_file: bool = False,
) -> Dict[str, Any]:
    doctors = [d.strip() for d in req.allowed_doctors if d.strip()]
    try:
        raw_key, base_record = generate_key_pair(
            req.client_id,
            env=req.env,
            rate_limit_rpm=req.rate_limit_rpm,
            allowed_doctors=doctors or None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    records = load_file_records(require_explicit=require_explicit_file)
    now_iso = utc_now_iso()
    record: Dict[str, Any] = {
        **base_record,
        "key_id": f"key_{base_record['sha256'][:12]}",
        "clinic_name": req.clinic_name.strip() or req.client_id.strip(),
        "env": req.env,
        "key_prefix": f"{raw_key[:14]}…{raw_key[-4:]}",
        "notes": req.notes.strip(),
        "created_at": now_iso,
        "last_used_at": "",
        "revoked_at": "",
    }
    records.append(record)
    save_file_records(records, require_explicit=require_explicit_file)
    return {
        "raw_key": raw_key,
        "record": public_record(record, get_meter(), latest_activity_by_client(), source="file", mutable=True),
        "env_snippet_client": f"SCRIBIN_API_KEY={raw_key}",
    }


def _validate_mutable_key_id(key_id: str) -> None:
    if not SAFE_KEY_ID_RE.match(key_id):
        raise HTTPException(status_code=400, detail="Invalid key_id.")
    if key_id.startswith("env_"):
        raise HTTPException(
            status_code=409,
            detail="This key is managed inline in SCRIBIN_API_KEYS (.env). Migrate it to SCRIBIN_API_KEYS_FILE to manage live.",
        )


def update_api_key_impl(
    key_id: str,
    req: UpdateKeyRequest,
    *,
    require_explicit_file: bool = False,
) -> Dict[str, Any]:
    _validate_mutable_key_id(key_id)
    records = load_file_records(require_explicit=require_explicit_file)
    for rec in records:
        if record_id(rec) == key_id:
            if req.clinic_name is not None:
                rec["clinic_name"] = req.clinic_name.strip() or str(rec.get("client_id") or "")
            if req.rate_limit_rpm is not None:
                rec["rate_limit_rpm"] = int(req.rate_limit_rpm)
            if req.allowed_doctors is not None:
                cleaned = [d.strip() for d in req.allowed_doctors if d.strip()]
                if cleaned:
                    rec["allowed_doctors"] = cleaned
                else:
                    rec.pop("allowed_doctors", None)
            if req.notes is not None:
                rec["notes"] = req.notes.strip()
            save_file_records(records, require_explicit=require_explicit_file)
            return {
                "record": public_record(rec, get_meter(), latest_activity_by_client(), source="file", mutable=True)
            }
    raise HTTPException(status_code=404, detail="API key not found.")


def set_api_key_active_impl(
    key_id: str,
    active: bool,
    *,
    require_explicit_file: bool = False,
) -> Dict[str, Any]:
    _validate_mutable_key_id(key_id)
    records = load_file_records(require_explicit=require_explicit_file)
    for rec in records:
        if record_id(rec) == key_id:
            rec["active"] = bool(active)
            rec["revoked"] = not bool(active)
            rec["revoked_at"] = "" if active else utc_now_iso()
            save_file_records(records, require_explicit=require_explicit_file)
            return {
                "status": "active" if active else "revoked",
                "record": public_record(rec, get_meter(), latest_activity_by_client(), source="file", mutable=True),
            }
    raise HTTPException(status_code=404, detail="API key not found.")


def delete_api_key_impl(key_id: str, *, require_explicit_file: bool = False) -> Dict[str, Any]:
    _validate_mutable_key_id(key_id)
    records = load_file_records(require_explicit=require_explicit_file)
    kept = [r for r in records if record_id(r) != key_id]
    if len(kept) == len(records):
        raise HTTPException(status_code=404, detail="API key not found.")
    save_file_records(kept, require_explicit=require_explicit_file)
    return {"status": "deleted", "key_id": key_id}


def get_api_logs_impl(
    event: str = "all",
    client_id: str = "",
    failures_only: bool = False,
    q: str = "",
    limit: int = 200,
) -> Dict[str, Any]:
    raw_entries = read_audit_entries(limit=1000)
    summary = summarize_logs(raw_entries)

    filtered: List[Dict[str, Any]] = []
    ev_filter = event.strip().upper()
    cid_filter = client_id.strip().lower()
    ql = q.strip().lower()

    for e in raw_entries:
        evt = str(e.get("event") or "").upper()
        sid = str(e.get("session_id") or "")
        meta = e.get("meta") if isinstance(e.get("meta"), dict) else {}
        if failures_only and evt not in ("API_ACCESS_DENIED", "BEDROCK_BLOCKED_PHI"):
            continue
        if ev_filter and ev_filter != "ALL" and evt != ev_filter:
            continue
        if cid_filter and cid_filter not in sid.lower():
            continue
        if ql:
            hay = (
                f"{evt} {sid} {meta.get('endpoint','')} {meta.get('method','')} "
                f"{meta.get('status_code','')} {meta.get('reason','')}"
            ).lower()
            if ql not in hay:
                continue
        filtered.append(
            {
                "ts_utc": e.get("ts_utc", ""),
                "event": evt,
                "client_id": sid,
                "method": meta.get("method", ""),
                "endpoint": meta.get("endpoint", ""),
                "status_code": meta.get("status_code", 200 if evt == "API_REQUEST" else None),
                "status": meta.get("status", ""),
                "model_id": meta.get("model_id", ""),
                "reason": meta.get("reason", ""),
                "category_counts": e.get("category_counts") or {},
            }
        )
        if len(filtered) >= limit:
            break

    return {"logs": filtered, "summary": summary}


def get_usage_breakdown_impl(month: str = "") -> Dict[str, Any]:
    db_path = usage_db_path()
    totals = {
        "completed_jobs": 0,
        "audio_minutes": 0.0,
        "stage_b_jobs": 0,
        "smart_review_tokens_in": 0,
        "smart_review_tokens_out": 0,
        "structuring_tokens_in": 0,
        "structuring_tokens_out": 0,
        "estimated_bedrock_usd": 0.0,
    }
    if not db_path.is_file():
        return {"month": month or "all", "tenants": [], "totals": totals, "db_exists": False}

    # Ensure online schema migration ran
    SQLiteUsageMeter(db_path)
    sql = (
        "SELECT tenant_slug, COUNT(*) AS jobs, COALESCE(SUM(audio_duration_sec), 0.0) AS total_sec, "
        "COALESCE(SUM(stage_b_used), 0) AS stage_b_jobs, "
        "COALESCE(SUM(sr_tokens_in), 0) AS sr_in, COALESCE(SUM(sr_tokens_out), 0) AS sr_out, "
        "COALESCE(SUM(struct_tokens_in), 0) AS st_in, COALESCE(SUM(struct_tokens_out), 0) AS st_out "
        "FROM usage_events WHERE status = 'done'"
    )
    params: List[Any] = []
    if month and re.fullmatch(r"\d{4}-\d{2}", month):
        sql += " AND recorded_at LIKE ?"
        params.append(f"{month}%")
    sql += " GROUP BY tenant_slug ORDER BY total_sec DESC"

    tenants: List[Dict[str, Any]] = []
    doctors: List[Dict[str, Any]] = []
    with closing(SQLiteUsageMeter(db_path)._connect()) as conn:
        for row in conn.execute(sql, params).fetchall():
            mins = round(float(row["total_sec"]) / 60.0, 2)
            sr_in, sr_out = int(row["sr_in"]), int(row["sr_out"])
            st_in, st_out = int(row["st_in"]), int(row["st_out"])
            cost = estimate_cost_usd(sr_in, sr_out, st_in, st_out)
            tenants.append(
                {
                    "tenant_slug": row["tenant_slug"],
                    "completed_jobs": int(row["jobs"]),
                    "audio_minutes": mins,
                    "stage_b_jobs": int(row["stage_b_jobs"]),
                    "smart_review_tokens_in": sr_in,
                    "smart_review_tokens_out": sr_out,
                    "structuring_tokens_in": st_in,
                    "structuring_tokens_out": st_out,
                    "estimated_bedrock_usd": cost,
                }
            )
            totals["completed_jobs"] += int(row["jobs"])
            totals["audio_minutes"] = round(totals["audio_minutes"] + mins, 2)
            totals["stage_b_jobs"] += int(row["stage_b_jobs"])
            totals["smart_review_tokens_in"] += sr_in
            totals["smart_review_tokens_out"] += sr_out
            totals["structuring_tokens_in"] += st_in
            totals["structuring_tokens_out"] += st_out
            totals["estimated_bedrock_usd"] = round(totals["estimated_bedrock_usd"] + cost, 4)

        doc_sql = (
            "SELECT tenant_slug, doctor_id, resolved_model_id, COUNT(*) AS jobs, "
            "COALESCE(SUM(audio_duration_sec), 0.0) AS total_sec, "
            "COALESCE(SUM(stage_b_used), 0) AS stage_b_jobs, "
            "COALESCE(SUM(sr_tokens_in), 0) AS sr_in, COALESCE(SUM(sr_tokens_out), 0) AS sr_out, "
            "COALESCE(SUM(struct_tokens_in), 0) AS st_in, COALESCE(SUM(struct_tokens_out), 0) AS st_out "
            "FROM usage_events WHERE status = 'done'"
        )
        if month and re.fullmatch(r"\d{4}-\d{2}", month):
            doc_sql += " AND recorded_at LIKE ?"
        doc_sql += " GROUP BY tenant_slug, doctor_id, resolved_model_id ORDER BY total_sec DESC"
        for row in conn.execute(doc_sql, params).fetchall():
            sr_in, sr_out = int(row["sr_in"]), int(row["sr_out"])
            st_in, st_out = int(row["st_in"]), int(row["st_out"])
            doctors.append(
                {
                    "tenant_slug": row["tenant_slug"],
                    "doctor_id": row["doctor_id"],
                    "resolved_model_id": row["resolved_model_id"],
                    "completed_jobs": int(row["jobs"]),
                    "audio_minutes": round(float(row["total_sec"]) / 60.0, 2),
                    "stage_b_jobs": int(row["stage_b_jobs"]),
                    "smart_review_tokens_in": sr_in,
                    "smart_review_tokens_out": sr_out,
                    "structuring_tokens_in": st_in,
                    "structuring_tokens_out": st_out,
                    "estimated_bedrock_usd": estimate_cost_usd(sr_in, sr_out, st_in, st_out),
                }
            )

    return {
        "month": month or "all",
        "tenants": tenants,
        "doctors": doctors,
        "totals": totals,
        "db_exists": True,
    }


def get_meta_impl(*, require_explicit_file: bool = False) -> Dict[str, Any]:
    raw_kf = os.environ.get("SCRIBIN_API_KEYS_FILE", "").strip()
    return {
        "keys_file_configured": bool(raw_kf),
        "keys_file": str(keys_file_path(require_explicit=False)) if raw_kf or not require_explicit_file else "",
        "env_keys_present": bool(os.environ.get("SCRIBIN_API_KEYS", "").strip()),
        "audit_log_exists": audit_log_path().is_file(),
        "usage_db_exists": usage_db_path().is_file(),
        "available_models": available_models(),
        "pricing": pricing_dict(),
    }


def read_clinic_guide_markdown() -> str:
    if not CLINIC_GUIDE_PATH.is_file():
        raise HTTPException(status_code=404, detail="Integration guide not found.")
    return CLINIC_GUIDE_PATH.read_text(encoding="utf-8")
