"""
pipeline/webhook.py: Zero-PHI HMAC-SHA256 outbound webhook signing & retry dispatcher.

Security guarantees:
  1. Requires HTTPS (except explicit dev-only SCRIBIN_ALLOW_LOCALHOST_WEBHOOK=true).
  2. Rejects private/loopback/link-local/metadata IPs (SSRF guard) and enforces optional
     SCRIBIN_WEBHOOK_ALLOWED_HOSTS allowlist.
  3. Signs every delivery as `t=<unix_ts>,v1=<hex_hmac_sha256>` over `<unix_ts>.<raw_body_utf8>`
     using SCRIBIN_WEBHOOK_SECRET.
  4. Never includes patient names, raw transcripts, audio paths, or API keys in webhook payloads.
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import logging
import os
import queue
import random
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_RETRY_DELAYS_STEP1 = (2.0, 6.0, 15.0)
DEFAULT_RETRY_DELAYS_STEP2 = (2.0, 8.0, 30.0, 120.0, 300.0)


def sign_webhook_payload(secret: str, timestamp: int, raw_body: bytes) -> str:
    """Return `t=<ts>,v1=<hex>` HMAC-SHA256 signature over `<ts>.<raw_body>`."""
    msg = f"{int(timestamp)}.".encode("utf-8") + raw_body
    digest = hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return f"t={int(timestamp)},v1={digest}"


def _is_blocked_ip(addr: str) -> bool:
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return True
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTP 3xx redirects so outbound webhooks cannot bypass SSRF host/IP checks."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, f"Webhook redirect blocked ({code})", headers, fp)


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def validate_webhook_url(url: str) -> Tuple[bool, str]:
    """Validate outbound webhook URL (HTTPS, optional host allowlist, SSRF IP block)."""
    raw = (url or "").strip()
    if not raw:
        return False, "webhook_url is empty."
    parsed = urllib.parse.urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "webhook_url is missing hostname."

    allow_local = os.environ.get("SCRIBIN_ALLOW_LOCALHOST_WEBHOOK", "").strip().lower() in ("1", "true", "yes")
    is_local_host = host in ("localhost", "127.0.0.1", "::1")
    if scheme != "https" and not (allow_local and is_local_host and scheme == "http"):
        return False, "webhook_url must use https://."

    allowed_raw = os.environ.get("SCRIBIN_WEBHOOK_ALLOWED_HOSTS", "").strip()
    if allowed_raw:
        allowed = {h.strip().lower() for h in allowed_raw.split(",") if h.strip()}
        if host not in allowed and not (allow_local and is_local_host):
            return False, f"webhook_url host '{host}' is not in SCRIBIN_WEBHOOK_ALLOWED_HOSTS."

    if allow_local and is_local_host:
        return True, ""

    # Block literal private/metadata IPs and DNS records resolving to private IPs.
    try:
        ipaddress.ip_address(host)
        if _is_blocked_ip(host):
            return False, "webhook_url cannot target private or loopback IP addresses."
        return True, ""
    except ValueError:
        pass

    try:
        infos = socket.getaddrinfo(host, parsed.port or 443, proto=socket.IPPROTO_TCP)
        for info in infos:
            addr = info[4][0]
            if _is_blocked_ip(addr):
                return False, "webhook_url resolves to a private or loopback IP address."
    except socket.gaierror:
        return False, f"webhook_url host '{host}' could not be resolved."
    return True, ""


def build_webhook_payload(
    *,
    event: str,
    delivery_id: str,
    job_id: str,
    client_job_ref: str,
    batch_id: str,
    tenant_slug: str,
    doctor_id: str,
    resolved_model_id: str,
    status: str,
    audio_duration_sec: Optional[float],
    processing_sec: Optional[float],
    stage_b_used: bool,
    doc_id: Optional[str],
    error: str,
    finished_at: float,
) -> Dict[str, Any]:
    """Build strictly zero-PHI webhook payload (metadata + pull pointers only)."""
    return {
        "event": event,
        "delivery_id": delivery_id,
        "job_id": job_id,
        "client_job_ref": client_job_ref or "",
        "batch_id": batch_id or "",
        "tenant_slug": tenant_slug,
        "doctor_id": doctor_id,
        "resolved_model_id": resolved_model_id,
        "status": status,
        "audio_duration_sec": audio_duration_sec,
        "processing_sec": processing_sec,
        "stage_b_used": bool(stage_b_used),
        "doc_id": doc_id,
        "result_url": f"/v1/jobs/{job_id}/result",
        "docx_download_url": f"/api/download/{doc_id}?fmt=docx" if doc_id else None,
        "error": error or "",
        "finished_at": round(float(finished_at), 3),
    }


def _default_retry_delays() -> Tuple[float, ...]:
    raw = os.environ.get("SCRIBIN_WEBHOOK_RETRY_DELAYS", "").strip()
    if raw:
        vals: List[float] = []
        for tok in raw.split(","):
            try:
                v = float(tok.strip())
                if v >= 0:
                    vals.append(v)
            except ValueError:
                pass
        if vals:
            return tuple(vals)
    return DEFAULT_RETRY_DELAYS_STEP1


class WebhookDispatcher:
    """Background HMAC-SHA256 webhook delivery pool with exponential backoff retries."""

    def __init__(
        self,
        *,
        secret: Optional[str] = None,
        retry_delays: Optional[Tuple[float, ...]] = None,
        timeout_sec: float = 10.0,
        worker_count: int = 2,
    ) -> None:
        self._secret_override = secret
        self._retry_delays = retry_delays
        self._timeout_sec = max(1.0, float(timeout_sec))
        self._worker_count = max(1, int(worker_count))
        self._queue: queue.Queue = queue.Queue(maxsize=1024)
        self._workers: List[threading.Thread] = []
        self._running = False
        self._lock = threading.Lock()
        self.delivered_count = 0
        self.failed_count = 0

    def _get_secret(self) -> str:
        if self._secret_override is not None:
            return self._secret_override
        return os.environ.get("SCRIBIN_WEBHOOK_SECRET", "").strip()

    def _get_delays(self) -> Tuple[float, ...]:
        if self._retry_delays is not None:
            return self._retry_delays
        return _default_retry_delays()

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            for i in range(self._worker_count):
                t = threading.Thread(target=self._loop, name=f"scribin-webhook-{i}", daemon=True)
                t.start()
                self._workers.append(t)

    def stop(self, timeout_sec: float = 3.0) -> None:
        with self._lock:
            if not self._running:
                return
            self._running = False
            workers = list(self._workers)
            self._workers.clear()
        for _ in workers:
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
        for t in workers:
            t.join(timeout=timeout_sec)

    def enqueue(self, url: str, event: str, payload: Dict[str, Any]) -> bool:
        """Enqueue a zero-PHI webhook delivery. Returns True if queued."""
        if not url:
            return False
        delivery_id = str(payload.get("delivery_id") or f"dlv_{uuid.uuid4().hex[:16]}")
        payload = {**payload, "delivery_id": delivery_id, "event": event}
        item = {
            "url": url,
            "event": event,
            "delivery_id": delivery_id,
            "payload": payload,
            "attempt": 0,
            "next_at": time.monotonic(),
        }
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            logger.warning("Webhook queue full; dropping delivery_id=%s event=%s", delivery_id, event)
            return False

    def deliver_once(self, url: str, event: str, delivery_id: str, raw_body: bytes) -> Tuple[bool, int]:
        """Perform one signed HTTP POST attempt. Returns (success, status_code)."""
        secret = self._get_secret()
        if not secret:
            logger.warning("SCRIBIN_WEBHOOK_SECRET not set; skipping webhook delivery_id=%s", delivery_id)
            return False, 0
        # Re-validate target URL right before connect to close DNS-rebinding TOCTOU windows.
        ok_url, reason = validate_webhook_url(url)
        if not ok_url:
            logger.warning("Webhook blocked by SSRF guard delivery_id=%s reason=%s", delivery_id, reason)
            return False, 400
        ts = int(time.time())
        sig = sign_webhook_payload(secret, ts, raw_body)
        req = urllib.request.Request(
            url,
            data=raw_body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "X-Scribin-Event": event,
                "X-Scribin-Delivery-Id": delivery_id,
                "X-Scribin-Timestamp": str(ts),
                "X-Scribin-Signature": sig,
            },
        )
        try:
            with _NO_REDIRECT_OPENER.open(req, timeout=self._timeout_sec) as resp:
                code = int(getattr(resp, "status", 200))
                resp.read()
                return (200 <= code < 300), code
        except urllib.error.HTTPError as exc:
            return False, int(exc.code)
        except Exception as exc:
            logger.debug("Webhook POST error delivery_id=%s err=%s", delivery_id, type(exc).__name__)
            return False, 0

    def _loop(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                with self._lock:
                    if not self._running:
                        return
                continue
            if item is None:
                return

            now = time.monotonic()
            wait = item["next_at"] - now
            if wait > 0:
                time.sleep(min(wait, 0.5))
                if time.monotonic() < item["next_at"]:
                    try:
                        self._queue.put_nowait(item)
                    except queue.Full:
                        pass
                    continue

            raw_body = json.dumps(item["payload"], separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            ok, status_code = self.deliver_once(item["url"], item["event"], item["delivery_id"], raw_body)
            if ok:
                with self._lock:
                    self.delivered_count += 1
                continue

            # Do not retry client configuration errors (400/401/403/404 except 408/429)
            delays = self._get_delays()
            attempt = int(item["attempt"])
            retryable = status_code == 0 or status_code >= 500 or status_code in (408, 429)
            if retryable and attempt < len(delays):
                base_delay = delays[attempt]
                jitter = base_delay * random.uniform(-0.15, 0.15) if base_delay > 0 else 0.0
                item["attempt"] = attempt + 1
                item["next_at"] = time.monotonic() + max(0.0, base_delay + jitter)
                try:
                    self._queue.put_nowait(item)
                except queue.Full:
                    with self._lock:
                        self.failed_count += 1
            else:
                with self._lock:
                    self.failed_count += 1
                logger.warning(
                    "Webhook delivery exhausted delivery_id=%s event=%s status=%d attempts=%d",
                    item["delivery_id"],
                    item["event"],
                    status_code,
                    attempt + 1,
                )
