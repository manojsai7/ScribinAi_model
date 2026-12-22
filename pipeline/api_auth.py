"""
pipeline/api_auth.py: Hashed per-client API key authentication, rate limiting, and tenant helpers.

Design guarantees:
  1. Controlled at call time via SCRIBIN_REQUIRE_API_KEY ("true"/"1"/"yes").
     When disabled, requests resolve to `local_dev` so localhost SSH-tunnel UI works smoothly.
  2. Accepts either `Authorization: Bearer <key>` or `X-API-Key: <key>`.
  3. Verifies SHA-256 hashes using constant-time `hmac.compare_digest` across configured keys
     so raw API keys are never stored on disk or compared directly.
  4. Fail-closed: when SCRIBIN_REQUIRE_API_KEY=true and no keys are configured (or a key is
     missing/invalid/revoked), protected endpoints return HTTP 401.
  5. Per-client sliding-window rate limiting (HTTP 429) and safe tenant path slugs.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, FrozenSet, List, Optional, Tuple

from fastapi import Header, HTTPException, Request

SAFE_CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{1,63}$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
LOCAL_DEV_CLIENT_ID = "local_dev"


@dataclass(frozen=True)
class ApiClient:
    """Authenticated API client context attached to a request."""

    client_id: str
    rate_limit_rpm: int = 60
    allowed_doctors: Optional[FrozenSet[str]] = None

    @property
    def is_local_dev(self) -> bool:
        return self.client_id == LOCAL_DEV_CLIENT_ID

    @property
    def tenant_slug(self) -> str:
        if self.is_local_dev:
            return LOCAL_DEV_CLIENT_ID
        cleaned = re.sub(r"[^A-Za-z0-9._\-]", "_", self.client_id).strip("._-")
        digest = hashlib.sha256(self.client_id.encode("utf-8")).hexdigest()[:8]
        return f"{cleaned[:40]}_{digest}" if cleaned else f"client_{digest}"

    def check_doctor_allowed(self, doctor_id: str) -> None:
        if self.allowed_doctors is not None and doctor_id.strip() not in self.allowed_doctors:
            raise HTTPException(
                status_code=403,
                detail=f"Client '{self.client_id}' is not authorized for doctor_id '{doctor_id}'.",
            )


@dataclass(frozen=True)
class _KeyRecord:
    client_id: str
    sha256_hex: str
    active: bool
    rate_limit_rpm: int
    allowed_doctors: Optional[FrozenSet[str]]


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-client 60-second sliding-window rate limiter."""

    def __init__(self, window_sec: float = 60.0):
        self.window_sec = float(window_sec)
        self._lock = threading.Lock()
        self._hits: Dict[str, Deque[float]] = {}

    def check_and_record(self, client_id: str, limit_rpm: int) -> Tuple[bool, int]:
        if limit_rpm <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - self.window_sec
        with self._lock:
            dq = self._hits.setdefault(client_id, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit_rpm:
                retry_after = max(1, int(round(self.window_sec - (now - dq[0]))))
                return False, retry_after
            dq.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = SlidingWindowRateLimiter(window_sec=60.0)


def hash_api_key(raw_key: str) -> str:
    """Return lowercase SHA-256 hex digest of a raw API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def is_api_key_required() -> bool:
    """Read SCRIBIN_REQUIRE_API_KEY at call time so env overrides and tests behave predictably."""
    return os.environ.get("SCRIBIN_REQUIRE_API_KEY", "").strip().lower() in ("1", "true", "yes")


def get_default_rate_limit_rpm() -> int:
    raw = os.environ.get("SCRIBIN_RATE_LIMIT_RPM", "60").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 60


def get_max_upload_bytes(env_var: str, default_mb: float) -> int:
    raw = os.environ.get(env_var, "").strip()
    try:
        mb = float(raw) if raw else float(default_mb)
    except ValueError:
        mb = float(default_mb)
    return max(1, int(mb * 1024 * 1024))


def _parse_record_dict(item: dict, default_rpm: int) -> Optional[_KeyRecord]:
    if not isinstance(item, dict):
        return None
    cid = str(item.get("client_id") or "").strip()
    digest = str(item.get("sha256") or item.get("key_hash") or "").strip().lower()
    if not SAFE_CLIENT_ID_RE.match(cid) or not SHA256_HEX_RE.match(digest):
        return None
    active = bool(item.get("active", True)) and not bool(item.get("revoked", False))
    try:
        rpm = int(item["rate_limit_rpm"]) if "rate_limit_rpm" in item and item["rate_limit_rpm"] is not None else default_rpm
    except (TypeError, ValueError):
        rpm = default_rpm
    allowed_raw = item.get("allowed_doctors")
    allowed: Optional[FrozenSet[str]] = None
    if isinstance(allowed_raw, (list, tuple, set)):
        cleaned = frozenset(str(x).strip() for x in allowed_raw if str(x).strip())
        if cleaned:
            allowed = cleaned
    return _KeyRecord(
        client_id=cid,
        sha256_hex=digest,
        active=active,
        rate_limit_rpm=max(0, rpm),
        allowed_doctors=allowed,
    )


def _parse_keys_raw(raw_text: str, default_rpm: int) -> List[_KeyRecord]:
    txt = (raw_text or "").strip()
    if not txt:
        return []
    records: List[_KeyRecord] = []
    if txt.startswith("[") or txt.startswith("{"):
        try:
            parsed = json.loads(txt)
        except json.JSONDecodeError:
            return []
        if isinstance(parsed, dict):
            # Support either {"keys": [...]} or {"client_id": {"sha256": ...}} or {"client_id": "<hex>"}
            if isinstance(parsed.get("keys"), list):
                items = parsed["keys"]
            else:
                items = []
                for k, v in parsed.items():
                    if isinstance(v, str):
                        items.append({"client_id": k, "sha256": v})
                    elif isinstance(v, dict):
                        items.append({"client_id": k, **v})
        elif isinstance(parsed, list):
            items = parsed
        else:
            items = []
        for it in items:
            rec = _parse_record_dict(it, default_rpm)
            if rec is not None:
                records.append(rec)
        return records

    # Compact format: client_id:sha256_hex[:rpm[:revoked]],...
    for entry in txt.split(","):
        parts = [p.strip() for p in entry.split(":")]
        if len(parts) < 2:
            continue
        cid, digest = parts[0], parts[1].lower()
        rpm = default_rpm
        active = True
        if len(parts) >= 3 and parts[2]:
            try:
                rpm = int(parts[2])
            except ValueError:
                rpm = default_rpm
        if len(parts) >= 4 and parts[3].lower() in ("revoked", "false", "0", "disabled"):
            active = False
        rec = _parse_record_dict(
            {"client_id": cid, "sha256": digest, "active": active, "rate_limit_rpm": rpm},
            default_rpm,
        )
        if rec is not None:
            records.append(rec)
    return records


def load_api_key_records() -> List[_KeyRecord]:
    """Load configured hashed API key records from SCRIBIN_API_KEYS and optional SCRIBIN_API_KEYS_FILE."""
    default_rpm = get_default_rate_limit_rpm()
    records: List[_KeyRecord] = []
    env_raw = os.environ.get("SCRIBIN_API_KEYS", "")
    if env_raw.strip():
        records.extend(_parse_keys_raw(env_raw, default_rpm))
    keys_file = os.environ.get("SCRIBIN_API_KEYS_FILE", "").strip()
    if keys_file:
        p = Path(keys_file)
        if p.is_file():
            try:
                records.extend(_parse_keys_raw(p.read_text(encoding="utf-8"), default_rpm))
            except OSError:
                pass
    return records


def extract_api_key(authorization: Optional[str], x_api_key: Optional[str]) -> Optional[str]:
    """Extract raw API key from `Authorization: Bearer <key>` or `X-API-Key: <key>`."""
    if authorization:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    return None


def verify_raw_api_key(raw_key: str, records: List[_KeyRecord]) -> Optional[_KeyRecord]:
    """Constant-time SHA-256 verification against all records (no early return on match)."""
    candidate_hex = hash_api_key(raw_key)
    matched: Optional[_KeyRecord] = None
    for rec in records:
        if hmac.compare_digest(candidate_hex, rec.sha256_hex) and rec.active:
            matched = rec
    return matched


def require_api_client(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> ApiClient:
    """FastAPI dependency enforcing API key auth and per-client rate limiting when enabled."""
    if not is_api_key_required():
        return ApiClient(client_id=LOCAL_DEV_CLIENT_ID, rate_limit_rpm=0, allowed_doctors=None)

    raw_key = extract_api_key(authorization, x_api_key)
    if not raw_key:
        raise HTTPException(
            status_code=401,
            detail="Missing API key. Provide 'Authorization: Bearer <key>' or 'X-API-Key: <key>'.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    records = load_api_key_records()
    matched = verify_raw_api_key(raw_key, records)
    if matched is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid or revoked API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    allowed, retry_after = rate_limiter.check_and_record(matched.client_id, matched.rate_limit_rpm)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded for client '{matched.client_id}' ({matched.rate_limit_rpm} req/min).",
            headers={"Retry-After": str(retry_after)},
        )

    return ApiClient(
        client_id=matched.client_id,
        rate_limit_rpm=matched.rate_limit_rpm,
        allowed_doctors=matched.allowed_doctors,
    )
