"""
pipeline/internal_admin_router.py: Fail-closed private VPC admin router mounted on `app.py`.

Strictly authenticated via dedicated `SCRIBIN_INTERNAL_ADMIN_TOKEN` (`X-Internal-Admin-Token`).
  - If `SCRIBIN_INTERNAL_ADMIN_TOKEN` is unset -> HTTP 503 (never silently open!).
  - Regular clinic `SCRIBIN_API_KEYS` are NEVER accepted here.
  - All responses include `Cache-Control: no-store`.
  - Rejected calls log `API_ACCESS_DENIED` to `phi_audit.jsonl`.
"""
from __future__ import annotations

import hmac
import os
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from fastapi.responses import PlainTextResponse

from pipeline.admin_console_core import (
    CreateKeyRequest,
    UpdateKeyRequest,
    audit_log_path,
    create_api_key_impl,
    delete_api_key_impl,
    get_api_logs_impl,
    get_meta_impl,
    get_usage_breakdown_impl,
    list_api_keys_impl,
    read_clinic_guide_markdown,
    set_api_key_active_impl,
    update_api_key_impl,
)
from pipeline.phi_vault import PhiAuditLogger


def _log_admin_denied(request: Request, status_code: int, reason: str) -> None:
    try:
        logger = PhiAuditLogger(log_path=audit_log_path())
        logger.log_event(
            "API_ACCESS_DENIED",
            session_id="internal_admin_guard",
            meta={
                "method": request.method,
                "endpoint": request.url.path,
                "status_code": int(status_code),
                "reason": reason,
            },
        )
    except Exception:
        pass


def _require_internal_admin(
    request: Request,
    response: Response,
    x_internal_admin_token: Optional[str] = Header(default=None, alias="X-Internal-Admin-Token"),
) -> None:
    response.headers["Cache-Control"] = "no-store"
    expected = os.environ.get("SCRIBIN_INTERNAL_ADMIN_TOKEN", "").strip()
    if not expected:
        _log_admin_denied(request, 503, "internal_admin_token_unconfigured")
        raise HTTPException(
            status_code=503,
            detail="Internal admin API is disabled (SCRIBIN_INTERNAL_ADMIN_TOKEN not configured).",
            headers={"Cache-Control": "no-store"},
        )
    provided = (x_internal_admin_token or "").strip()
    if not provided or not hmac.compare_digest(provided, expected):
        _log_admin_denied(request, 401, "invalid_internal_admin_token")
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing internal admin token.",
            headers={"Cache-Control": "no-store"},
        )


router = APIRouter(
    prefix="/internal/admin",
    tags=["internal-admin"],
    dependencies=[Depends(_require_internal_admin)],
)


@router.get("/meta")
def internal_get_meta():
    return get_meta_impl(require_explicit_file=True)


@router.get("/api-keys")
def internal_list_api_keys(
    q: str = Query("", max_length=100),
    status: str = Query("all"),
):
    return list_api_keys_impl(q=q, status=status, require_explicit_file=True)


@router.post("/api-keys", status_code=201)
def internal_create_api_key(req: CreateKeyRequest):
    return create_api_key_impl(req, require_explicit_file=True)


@router.patch("/api-keys/{key_id}")
def internal_update_api_key(key_id: str, req: UpdateKeyRequest):
    return update_api_key_impl(key_id, req, require_explicit_file=True)


@router.post("/api-keys/{key_id}/revoke")
def internal_revoke_api_key(key_id: str):
    return set_api_key_active_impl(key_id, False, require_explicit_file=True)


@router.post("/api-keys/{key_id}/reactivate")
def internal_reactivate_api_key(key_id: str):
    return set_api_key_active_impl(key_id, True, require_explicit_file=True)


@router.delete("/api-keys/{key_id}")
def internal_delete_api_key(key_id: str):
    return delete_api_key_impl(key_id, require_explicit_file=True)


@router.get("/api-logs")
def internal_get_api_logs(
    event: str = Query("all"),
    client_id: str = Query("", max_length=64),
    failures_only: bool = Query(False),
    q: str = Query("", max_length=100),
    limit: int = Query(200, ge=1, le=1000),
):
    return get_api_logs_impl(event=event, client_id=client_id, failures_only=failures_only, q=q, limit=limit)


@router.get("/usage")
def internal_get_usage(month: str = Query("", max_length=7)):
    return get_usage_breakdown_impl(month=month)


@router.get("/docs/clinic-guide")
def internal_download_clinic_guide():
    return PlainTextResponse(
        read_clinic_guide_markdown(),
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": 'attachment; filename="SCRIBINAI_CLINIC_API_INTEGRATION_GUIDE.md"',
        },
    )
