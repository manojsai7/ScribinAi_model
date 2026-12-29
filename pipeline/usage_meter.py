"""
pipeline/usage_meter.py: Idempotent, zero-PHI usage metering behind a pluggable backend protocol.

Design guarantees:
  1. `UsageMeterBackend` Protocol lets local dev use SQLite (`SQLiteUsageMeter`) and Phase 2B/3
     swap in DynamoDB (`put_item` with `attribute_not_exists(job_id)`) or RDS PostgreSQL
     (`INSERT ... ON CONFLICT (job_id) DO NOTHING`) without changing callers.
  2. Zero PHI: records only `job_id`, `recorded_at`, `tenant_slug`, `doctor_id`,
     `audio_duration_sec`, `duration_source`, `resolved_model_id`, `stage_b_used`,
     `bedrock_tokens_in`, `bedrock_tokens_out`, and `status`.
  3. Prefers actual decoded duration from Stage A (`result["audio_duration_sec"]`) over
     header probe so headerless `.webm` blobs never log 0/NULL minutes.
  4. Bills ONLY completed jobs (`status == "done"`). Duplicate calls for the same `job_id`
     (e.g., retries or Stage A + Stage B handoffs) are ignored idempotently.
  5. Non-fatal: write errors log a zero-PHI warning and never break job delivery.
"""
from __future__ import annotations

import logging
import os
import sqlite3
import threading
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple

logger = logging.getLogger(__name__)

DEFAULT_USAGE_DB_PATH = Path(__file__).resolve().parent.parent / "outputs" / "logs" / "usage_meter.sqlite3"


@dataclass(frozen=True)
class UsageEvent:
    """Zero-PHI completed-job billing record."""

    job_id: str
    recorded_at: str
    tenant_slug: str
    doctor_id: str
    audio_duration_sec: float
    duration_source: str
    resolved_model_id: str
    stage_b_used: bool
    bedrock_tokens_in: int = 0
    bedrock_tokens_out: int = 0
    status: str = "done"


class UsageMeterBackend(Protocol):
    """Pluggable backend seam (SQLite dev -> DynamoDB / RDS Postgres in Phase 2B/3)."""

    def record_event(self, event: UsageEvent) -> bool: ...

    def summarize_tenant(self, tenant_slug: str, month_prefix: Optional[str] = None) -> Dict[str, Any]: ...


class SQLiteUsageMeter:
    """Thread-safe local SQLite implementation with `job_id PRIMARY KEY` idempotency."""

    def __init__(self, db_path: str | Path = DEFAULT_USAGE_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            with closing(self._connect()) as conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA busy_timeout=5000;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS usage_events (
                        job_id              TEXT PRIMARY KEY,
                        recorded_at         TEXT NOT NULL,
                        tenant_slug         TEXT NOT NULL,
                        doctor_id           TEXT NOT NULL,
                        audio_duration_sec  REAL NOT NULL,
                        duration_source     TEXT NOT NULL,
                        resolved_model_id   TEXT NOT NULL,
                        stage_b_used        INTEGER NOT NULL DEFAULT 0,
                        bedrock_tokens_in   INTEGER NOT NULL DEFAULT 0,
                        bedrock_tokens_out  INTEGER NOT NULL DEFAULT 0,
                        status              TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_usage_tenant_month ON usage_events (tenant_slug, recorded_at)"
                )
                conn.commit()

    def record_event(self, event: UsageEvent) -> bool:
        """Insert once by unique `job_id`. Returns True if newly inserted, False if duplicate/skipped."""
        if event.status != "done":
            return False
        with self._lock:
            with closing(self._connect()) as conn:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO usage_events (
                        job_id, recorded_at, tenant_slug, doctor_id,
                        audio_duration_sec, duration_source, resolved_model_id,
                        stage_b_used, bedrock_tokens_in, bedrock_tokens_out, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event.job_id,
                        event.recorded_at,
                        event.tenant_slug,
                        event.doctor_id,
                        round(max(0.0, float(event.audio_duration_sec)), 2),
                        event.duration_source,
                        event.resolved_model_id,
                        1 if event.stage_b_used else 0,
                        max(0, int(event.bedrock_tokens_in)),
                        max(0, int(event.bedrock_tokens_out)),
                        event.status,
                    ),
                )
                conn.commit()
                return cur.rowcount == 1

    def summarize_tenant(self, tenant_slug: str, month_prefix: Optional[str] = None) -> Dict[str, Any]:
        """Aggregate zero-PHI completed jobs & audio minutes for a tenant (optionally YYYY-MM)."""
        query = (
            "SELECT COUNT(*) AS jobs, COALESCE(SUM(audio_duration_sec), 0.0) AS total_sec, "
            "COALESCE(SUM(stage_b_used), 0) AS stage_b_jobs, "
            "COALESCE(SUM(bedrock_tokens_in), 0) AS tokens_in, "
            "COALESCE(SUM(bedrock_tokens_out), 0) AS tokens_out "
            "FROM usage_events WHERE tenant_slug = ? AND status = 'done'"
        )
        params: List[Any] = [tenant_slug]
        if month_prefix:
            query += " AND recorded_at LIKE ?"
            params.append(f"{month_prefix}%")
        with self._lock:
            with closing(self._connect()) as conn:
                row = conn.execute(query, params).fetchone()
        total_sec = float(row["total_sec"]) if row else 0.0
        return {
            "tenant_slug": tenant_slug,
            "month": month_prefix or "all",
            "completed_jobs": int(row["jobs"]) if row else 0,
            "audio_duration_sec": round(total_sec, 2),
            "audio_minutes": round(total_sec / 60.0, 2),
            "stage_b_jobs": int(row["stage_b_jobs"]) if row else 0,
            "bedrock_tokens_in": int(row["tokens_in"]) if row else 0,
            "bedrock_tokens_out": int(row["tokens_out"]) if row else 0,
        }


def resolve_billing_duration(
    stage_a_duration_sec: Optional[float],
    header_duration_sec: Optional[float],
) -> Tuple[float, str]:
    """Prefer decoded Stage A duration over header probe (handles headerless .webm cleanly)."""
    for val, src in ((stage_a_duration_sec, "decoded_stage_a"), (header_duration_sec, "header_probe")):
        if val is not None:
            try:
                fval = float(val)
                if fval > 0.0:
                    return round(fval, 2), src
            except (TypeError, ValueError):
                continue
    return 0.0, "unknown"


def _extract_bedrock_tokens(result: Dict[str, Any]) -> Tuple[int, int]:
    tok_in = 0
    tok_out = 0

    def _add(u: Any) -> None:
        nonlocal tok_in, tok_out
        if not isinstance(u, dict):
            return
        in_val = u.get("input_tokens") if u.get("input_tokens") is not None else u.get("inputTokens")
        out_val = u.get("output_tokens") if u.get("output_tokens") is not None else u.get("outputTokens")
        tok_in += int(in_val or 0)
        tok_out += int(out_val or 0)

    sr = result.get("smart_review")
    if isinstance(sr, dict):
        _add(sr.get("usage"))
    doc = result.get("document")
    if isinstance(doc, dict):
        st = doc.get("structured") or {}
        if isinstance(st, dict):
            _add(st.get("usage"))
    return tok_in, tok_out


def record_completed_job(
    meter: Optional[UsageMeterBackend],
    *,
    job_id: str,
    tenant_slug: str,
    doctor_id: str,
    status: str,
    header_duration_sec: Optional[float],
    result: Optional[Dict[str, Any]],
    stage_b_used: bool = False,
) -> bool:
    """
    Safely emit one idempotent zero-PHI usage row for a completed job.
    Non-fatal: logs a zero-PHI warning on any backend error.
    """
    if meter is None or status != "done":
        return False
    res = result if isinstance(result, dict) else {}
    dur_sec, dur_src = resolve_billing_duration(res.get("audio_duration_sec"), header_duration_sec)
    resolved_model = str(res.get("resolved_model_id") or res.get("backend") or "unknown")
    tok_in, tok_out = _extract_bedrock_tokens(res)
    event = UsageEvent(
        job_id=job_id,
        recorded_at=datetime.now(timezone.utc).isoformat(),
        tenant_slug=tenant_slug,
        doctor_id=doctor_id,
        audio_duration_sec=dur_sec,
        duration_source=dur_src,
        resolved_model_id=resolved_model,
        stage_b_used=bool(stage_b_used or res.get("smart_review") or res.get("document")),
        bedrock_tokens_in=tok_in,
        bedrock_tokens_out=tok_out,
        status=status,
    )
    try:
        return bool(meter.record_event(event))
    except Exception as exc:
        logger.warning(
            "Usage metering write failed (non-fatal) job_id=%s tenant=%s err=%s",
            job_id,
            tenant_slug,
            type(exc).__name__,
        )
        return False


def create_default_usage_meter() -> Optional[SQLiteUsageMeter]:
    """Create local SQLite meter unless explicitly disabled via SCRIBIN_USAGE_METER_ENABLED=false."""
    enabled = os.environ.get("SCRIBIN_USAGE_METER_ENABLED", "true").strip().lower()
    if enabled in ("0", "false", "no"):
        return None
    raw_path = os.environ.get("SCRIBIN_USAGE_DB_PATH", "").strip()
    path = Path(raw_path) if raw_path else DEFAULT_USAGE_DB_PATH
    try:
        return SQLiteUsageMeter(path)
    except Exception as exc:
        logger.warning("Could not initialize SQLiteUsageMeter (%s); metering disabled.", type(exc).__name__)
        return None
