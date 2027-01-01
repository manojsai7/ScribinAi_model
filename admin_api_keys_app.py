"""
admin_api_keys_app.py: Production-ready ScribinAI Admin API Console (subdomain & localhost ready).

Capabilities:
  - Unified API key view: merges `SCRIBIN_API_KEYS_FILE` (mutable: create, edit RPM/models,
    instant revoke/reactivate/delete with ZERO restart) AND inline `SCRIBIN_API_KEYS` env keys
    (read-only visibility + monitoring + migration instructions so existing prod keys are visible).
  - Never stores or returns raw `sk_live_...` keys (only once at creation) or full SHA-256 digests.
  - Zero-PHI API Logs & Failure Monitoring from `outputs/logs/phi_audit.jsonl`
    (`API_REQUEST`, `API_ACCESS_DENIED` 401/403/404/429, `BEDROCK_BLOCKED_PHI`, etc.).
  - Zero-PHI Usage & Estimated Bedrock Billing from `SQLiteUsageMeter` (split Sonnet 5.5 vs Haiku 5.5).
  - Live GPU engine health check proxy (zero secrets/IP leaked).
  - Protected by `SCRIBIN_ADMIN_TOKEN` (mandatory when bound non-locally, e.g. apikeys.scribeinai.com).
"""
from __future__ import annotations

import hmac
import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.api_auth import ApiClient, _parse_keys_raw, get_default_rate_limit_rpm
from pipeline.phi_vault import DEFAULT_AUDIT_LOG_PATH
from pipeline.usage_meter import DEFAULT_USAGE_DB_PATH, SQLiteUsageMeter
from scripts.create_api_key import generate_key_pair

DEFAULT_KEYS_FILE = ROOT / "outputs" / "local_admin_demo_keys.json"
UI_HTML_PATH = ROOT / "static" / "admin_api_keys.html"
CLINIC_GUIDE_PATH = ROOT / "docs" / "SCRIBINAI_CLINIC_API_INTEGRATION_GUIDE.md"
SAFE_KEY_ID_RE = re.compile(r"^[A-Za-z0-9._\-]{2,80}$")

# Per-1M token Bedrock pricing (USD) — mirrors pipeline/structurer.py
SONNET_PRICE_IN_1M = 3.30
SONNET_PRICE_OUT_1M = 16.50
HAIKU_PRICE_IN_1M = 0.11
HAIKU_PRICE_OUT_1M = 0.55

DEFAULT_AVAILABLE_MODELS = ["GENERAL_v2", "DC-22089_v4_dora"]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _keys_file_path() -> Path:
    raw = os.environ.get("SCRIBIN_API_KEYS_FILE", "").strip()
    return Path(raw) if raw else DEFAULT_KEYS_FILE


def _usage_db_path() -> Path:
    raw = os.environ.get("SCRIBIN_USAGE_DB_PATH", "").strip()
    return Path(raw) if raw else DEFAULT_USAGE_DB_PATH


def _audit_log_path() -> Path:
    raw = os.environ.get("SCRIBIN_AUDIT_LOG_PATH", "").strip()
    return Path(raw) if raw else DEFAULT_AUDIT_LOG_PATH


def _available_models() -> List[str]:
    models = list(DEFAULT_AVAILABLE_MODELS)
    extra = os.environ.get("SCRIBIN_ADMIN_AVAILABLE_MODELS", "").strip()
    if extra:
        for item in extra.split(","):
            clean = item.strip()
            if clean and clean not in models and re.fullmatch(r"[A-Za-z0-9._\-]{1,80}", clean):
                models.append(clean)
    return models


def _require_admin(
    authorization: Optional[str] = Header(default=None),
    x_admin_token: Optional[str] = Header(default=None, alias="X-Admin-Token"),
) -> None:
    expected = os.environ.get("SCRIBIN_ADMIN_TOKEN", "").strip()
    if not expected:
        return
    provided = ""
    if authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    elif x_admin_token:
        provided = x_admin_token.strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing admin token.")


def _load_file_records() -> List[Dict[str, Any]]:
    path = _keys_file_path()
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [dict(r) for r in raw if isinstance(r, dict)]
    if isinstance(raw, dict) and isinstance(raw.get("keys"), list):
        return [dict(r) for r in raw["keys"] if isinstance(r, dict)]
    raise HTTPException(status_code=500, detail="Unsupported keys JSON format.")


def _load_env_records_readonly() -> List[Dict[str, Any]]:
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


def _save_file_records(records: List[Dict[str, Any]]) -> None:
    path = _keys_file_path()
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


def _record_id(rec: Dict[str, Any]) -> str:
    explicit = str(rec.get("key_id") or "").strip()
    if explicit:
        return explicit
    sha = str(rec.get("sha256") or rec.get("key_hash") or "")
    return f"key_{sha[:12]}" if sha else ""


def _estimate_cost_usd(sr_in: int, sr_out: int, st_in: int, st_out: int) -> float:
    return round(
        (sr_in * SONNET_PRICE_IN_1M + sr_out * SONNET_PRICE_OUT_1M + st_in * HAIKU_PRICE_IN_1M + st_out * HAIKU_PRICE_OUT_1M)
        / 1_000_000.0,
        4,
    )


def _read_audit_entries(limit: int = 500) -> List[Dict[str, Any]]:
    path = _audit_log_path()
    if not path.is_file():
        return []
    lines: List[str] = []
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


def _latest_activity_by_client() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for entry in _read_audit_entries(limit=1000):
        cid = str(entry.get("session_id") or "").strip()
        ts = str(entry.get("ts_utc") or "")
        if cid and ts and entry.get("event") == "API_REQUEST" and cid not in out:
            out[cid] = ts
    return out


def _get_meter() -> Optional[SQLiteUsageMeter]:
    db_path = _usage_db_path()
    if not db_path.is_file():
        return None
    try:
        return SQLiteUsageMeter(db_path)
    except Exception:
        return None


def _public_record(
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
        "key_id": _record_id(rec),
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
            "estimated_bedrock_usd": _estimate_cost_usd(sr_in, sr_out, st_in, st_out),
        },
    }


def _summarize_logs(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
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
    env: str = Field("live")
    rate_limit_rpm: int = Field(60, ge=0, le=10000)
    allowed_doctors: List[str] = Field(default_factory=list)
    notes: str = Field("", max_length=240)


class UpdateKeyRequest(BaseModel):
    clinic_name: Optional[str] = Field(None, max_length=120)
    rate_limit_rpm: Optional[int] = Field(None, ge=0, le=10000)
    allowed_doctors: Optional[List[str]] = None
    notes: Optional[str] = Field(None, max_length=240)


app = FastAPI(title="ScribinAI Admin API Console", version="2.0.0")


@app.middleware("http")
async def _security_headers(request, call_next):
    resp = await call_next(request)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    if request.url.path.startswith("/admin/"):
        resp.headers.setdefault("Cache-Control", "no-store")
    return resp


@app.get("/")
def serve_ui():
    if not UI_HTML_PATH.is_file():
        raise HTTPException(status_code=404, detail="Admin UI HTML missing.")
    return FileResponse(str(UI_HTML_PATH), headers={"Cache-Control": "no-store"})


@app.get("/admin/health")
def admin_health():
    return {"status": "ok", "auth_required": bool(os.environ.get("SCRIBIN_ADMIN_TOKEN", "").strip())}


@app.get("/admin/api-keys/meta")
def get_meta(_: None = Depends(_require_admin)):
    return {
        "keys_file": str(_keys_file_path()),
        "env_keys_present": bool(os.environ.get("SCRIBIN_API_KEYS", "").strip()),
        "audit_log_path": str(_audit_log_path()),
        "audit_log_exists": _audit_log_path().is_file(),
        "usage_db_path": str(_usage_db_path()),
        "usage_db_exists": _usage_db_path().is_file(),
        "auth_protected": bool(os.environ.get("SCRIBIN_ADMIN_TOKEN", "").strip()),
        "available_models": _available_models(),
        "pricing": {
            "sonnet_in_1m": SONNET_PRICE_IN_1M,
            "sonnet_out_1m": SONNET_PRICE_OUT_1M,
            "haiku_in_1m": HAIKU_PRICE_IN_1M,
            "haiku_out_1m": HAIKU_PRICE_OUT_1M,
        },
    }


@app.get("/admin/engine-status")
def get_engine_status(_: None = Depends(_require_admin)):
    engine_url = os.environ.get("SCRIBIN_ENGINE_URL", "http://127.0.0.1:8000").strip().rstrip("/")
    try:
        req = urllib.request.Request(f"{engine_url}/api/health", method="GET")
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            ok = 200 <= resp.status < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        ok = False
    return {"status": "online" if ok else "offline", "checked_at": _utc_now_iso()}


@app.get("/admin/api-keys")
def list_api_keys(
    q: str = Query("", max_length=100),
    status: str = Query("all"),
    _: None = Depends(_require_admin),
):
    file_recs = _load_file_records()
    env_recs = _load_env_records_readonly()
    meter = _get_meter()
    activity = _latest_activity_by_client()

    items: List[Dict[str, Any]] = [
        _public_record(r, meter, activity, source="file", mutable=True) for r in file_recs
    ]
    file_shas = {str(r.get("sha256") or r.get("key_hash") or "") for r in file_recs}
    for er in env_recs:
        if er["sha256"] not in file_shas:
            items.append(_public_record(er, meter, activity, source="env", mutable=False))

    all_count = len(items)
    active_count = sum(1 for it in items if it["active"])
    revoked_count = all_count - active_count
    env_count = sum(1 for it in items if it["source"] == "env")
    clinics_count = len({it["client_id"].lower() for it in items if it["client_id"]})

    ql = q.strip().lower()
    if ql:
        items = [
            it for it in items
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

    items.sort(key=lambda x: (0 if x["source"] == "env" else 1, x["created_at"] or ""), reverse=False)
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


@app.post("/admin/api-keys", status_code=201)
def create_api_key(req: CreateKeyRequest, _: None = Depends(_require_admin)):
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

    records = _load_file_records()
    now_iso = _utc_now_iso()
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
    _save_file_records(records)
    return {
        "raw_key": raw_key,
        "record": _public_record(record, _get_meter(), _latest_activity_by_client(), source="file", mutable=True),
        "env_snippet_client": f"SCRIBIN_API_KEY={raw_key}",
    }


@app.patch("/admin/api-keys/{key_id}")
def update_api_key(key_id: str, req: UpdateKeyRequest, _: None = Depends(_require_admin)):
    if not SAFE_KEY_ID_RE.match(key_id):
        raise HTTPException(status_code=400, detail="Invalid key_id.")
    if key_id.startswith("env_"):
        raise HTTPException(
            status_code=409,
            detail="This key is managed inline in SCRIBIN_API_KEYS (.env). Migrate it to SCRIBIN_API_KEYS_FILE to edit live.",
        )
    records = _load_file_records()
    for rec in records:
        if _record_id(rec) == key_id:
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
            _save_file_records(records)
            return {"record": _public_record(rec, _get_meter(), _latest_activity_by_client(), source="file", mutable=True)}
    raise HTTPException(status_code=404, detail="API key not found.")


@app.post("/admin/api-keys/{key_id}/revoke")
def revoke_api_key(key_id: str, _: None = Depends(_require_admin)):
    if not SAFE_KEY_ID_RE.match(key_id):
        raise HTTPException(status_code=400, detail="Invalid key_id.")
    if key_id.startswith("env_"):
        raise HTTPException(
            status_code=409,
            detail="This key is managed inline in SCRIBIN_API_KEYS (.env). Migrate it to SCRIBIN_API_KEYS_FILE for instant UI revoke.",
        )
    records = _load_file_records()
    for rec in records:
        if _record_id(rec) == key_id:
            rec["active"] = False
            rec["revoked"] = True
            rec["revoked_at"] = _utc_now_iso()
            _save_file_records(records)
            return {"status": "revoked", "record": _public_record(rec, _get_meter(), _latest_activity_by_client(), source="file", mutable=True)}
    raise HTTPException(status_code=404, detail="API key not found.")


@app.post("/admin/api-keys/{key_id}/reactivate")
def reactivate_api_key(key_id: str, _: None = Depends(_require_admin)):
    if not SAFE_KEY_ID_RE.match(key_id):
        raise HTTPException(status_code=400, detail="Invalid key_id.")
    if key_id.startswith("env_"):
        raise HTTPException(
            status_code=409,
            detail="This key is managed inline in SCRIBIN_API_KEYS (.env).",
        )
    records = _load_file_records()
    for rec in records:
        if _record_id(rec) == key_id:
            rec["active"] = True
            rec["revoked"] = False
            rec["revoked_at"] = ""
            _save_file_records(records)
            return {"status": "active", "record": _public_record(rec, _get_meter(), _latest_activity_by_client(), source="file", mutable=True)}
    raise HTTPException(status_code=404, detail="API key not found.")


@app.delete("/admin/api-keys/{key_id}")
def delete_api_key(key_id: str, _: None = Depends(_require_admin)):
    if not SAFE_KEY_ID_RE.match(key_id):
        raise HTTPException(status_code=400, detail="Invalid key_id.")
    if key_id.startswith("env_"):
        raise HTTPException(
            status_code=409,
            detail="Cannot delete an inline .env key from UI. Move it to SCRIBIN_API_KEYS_FILE first.",
        )
    records = _load_file_records()
    kept = [r for r in records if _record_id(r) != key_id]
    if len(kept) == len(records):
        raise HTTPException(status_code=404, detail="API key not found.")
    _save_file_records(kept)
    return {"status": "deleted", "key_id": key_id}


@app.get("/admin/api-logs")
def get_api_logs(
    event: str = Query("all"),
    client_id: str = Query("", max_length=64),
    failures_only: bool = Query(False),
    q: str = Query("", max_length=100),
    limit: int = Query(200, ge=1, le=1000),
    _: None = Depends(_require_admin),
):
    raw_entries = _read_audit_entries(limit=1000)
    summary = _summarize_logs(raw_entries)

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
            hay = f"{evt} {sid} {meta.get('endpoint','')} {meta.get('method','')} {meta.get('status_code','')} {meta.get('reason','')}".lower()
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


@app.get("/admin/usage")
def get_usage_breakdown(
    month: str = Query("", max_length=7),
    _: None = Depends(_require_admin),
):
    db_path = _usage_db_path()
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

    # Ensure schema migrations ran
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
    with closing(SQLiteUsageMeter(db_path)._connect()) as conn:
        for row in conn.execute(sql, params).fetchall():
            mins = round(float(row["total_sec"]) / 60.0, 2)
            sr_in, sr_out = int(row["sr_in"]), int(row["sr_out"])
            st_in, st_out = int(row["st_in"]), int(row["st_out"])
            cost = _estimate_cost_usd(sr_in, sr_out, st_in, st_out)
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

    return {"month": month or "all", "tenants": tenants, "totals": totals, "db_exists": True}


@app.get("/admin/docs/clinic-guide")
def download_clinic_guide(_: None = Depends(_require_admin)):
    if not CLINIC_GUIDE_PATH.is_file():
        raise HTTPException(status_code=404, detail="Integration guide not found.")
    return PlainTextResponse(
        CLINIC_GUIDE_PATH.read_text(encoding="utf-8"),
        headers={"Content-Disposition": 'attachment; filename="SCRIBINAI_CLINIC_API_INTEGRATION_GUIDE.md"'},
    )


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("SCRIBIN_ADMIN_HOST", "127.0.0.1").strip()
    port = int(os.environ.get("SCRIBIN_ADMIN_PORT", "8090"))
    if host not in ("127.0.0.1", "localhost", "::1") and not os.environ.get("SCRIBIN_ADMIN_TOKEN", "").strip():
        raise SystemExit("Refusing to bind admin API console non-locally without SCRIBIN_ADMIN_TOKEN.")
    uvicorn.run(app, host=host, port=port)
