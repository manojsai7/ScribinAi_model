"""
admin_api_keys_app.py: Standalone ScribinAI Admin API Console (localhost / fallback).

Reuses `pipeline/admin_console_core.py` so the standalone console and the
private VPC `/internal/admin/*` router on `app.py` share one source of truth.
"""
from __future__ import annotations

import hmac
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.admin_console_core import (
    CreateKeyRequest,
    UpdateKeyRequest,
    create_api_key_impl,
    delete_api_key_impl,
    get_api_logs_impl,
    get_meta_impl,
    get_usage_breakdown_impl,
    list_api_keys_impl,
    read_clinic_guide_markdown,
    set_api_key_active_impl,
    update_api_key_impl,
    utc_now_iso,
)

UI_HTML_PATH = ROOT / "static" / "admin_api_keys.html"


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
    meta = get_meta_impl(require_explicit_file=False)
    meta["auth_protected"] = bool(os.environ.get("SCRIBIN_ADMIN_TOKEN", "").strip())
    return meta


@app.get("/admin/engine-status")
def get_engine_status(_: None = Depends(_require_admin)):
    engine_url = os.environ.get("SCRIBIN_ENGINE_URL", "http://127.0.0.1:8000").strip().rstrip("/")
    try:
        req = urllib.request.Request(f"{engine_url}/api/health", method="GET")
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            ok = 200 <= resp.status < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        ok = False
    return {"status": "online" if ok else "offline", "checked_at": utc_now_iso()}


@app.get("/admin/api-keys")
def list_api_keys(
    q: str = Query("", max_length=100),
    status: str = Query("all"),
    _: None = Depends(_require_admin),
):
    return list_api_keys_impl(q=q, status=status, require_explicit_file=False)


@app.post("/admin/api-keys", status_code=201)
def create_api_key(req: CreateKeyRequest, _: None = Depends(_require_admin)):
    return create_api_key_impl(req, require_explicit_file=False)


@app.patch("/admin/api-keys/{key_id}")
def update_api_key(key_id: str, req: UpdateKeyRequest, _: None = Depends(_require_admin)):
    return update_api_key_impl(key_id, req, require_explicit_file=False)


@app.post("/admin/api-keys/{key_id}/revoke")
def revoke_api_key(key_id: str, _: None = Depends(_require_admin)):
    return set_api_key_active_impl(key_id, False, require_explicit_file=False)


@app.post("/admin/api-keys/{key_id}/reactivate")
def reactivate_api_key(key_id: str, _: None = Depends(_require_admin)):
    return set_api_key_active_impl(key_id, True, require_explicit_file=False)


@app.delete("/admin/api-keys/{key_id}")
def delete_api_key(key_id: str, _: None = Depends(_require_admin)):
    return delete_api_key_impl(key_id, require_explicit_file=False)


@app.get("/admin/api-logs")
def get_api_logs(
    event: str = Query("all"),
    client_id: str = Query("", max_length=64),
    failures_only: bool = Query(False),
    q: str = Query("", max_length=100),
    limit: int = Query(200, ge=1, le=1000),
    _: None = Depends(_require_admin),
):
    return get_api_logs_impl(event=event, client_id=client_id, failures_only=failures_only, q=q, limit=limit)


@app.get("/admin/usage")
def get_usage_breakdown(
    month: str = Query("", max_length=7),
    _: None = Depends(_require_admin),
):
    return get_usage_breakdown_impl(month=month)


@app.get("/admin/docs/clinic-guide")
def download_clinic_guide(_: None = Depends(_require_admin)):
    return PlainTextResponse(
        read_clinic_guide_markdown(),
        headers={"Content-Disposition": 'attachment; filename="SCRIBINAI_CLINIC_API_INTEGRATION_GUIDE.md"'},
    )


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("SCRIBIN_ADMIN_HOST", "127.0.0.1").strip()
    port = int(os.environ.get("SCRIBIN_ADMIN_PORT", "8090"))
    if host not in ("127.0.0.1", "localhost", "::1") and not os.environ.get("SCRIBIN_ADMIN_TOKEN", "").strip():
        raise SystemExit("Refusing to bind admin API console non-locally without SCRIBIN_ADMIN_TOKEN.")
    uvicorn.run(app, host=host, port=port)
