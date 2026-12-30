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
    """Zero-PHI completed-job billing record with per-model Bedrock token split."""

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
    sr_model_id: str = ""
    sr_tokens_in: int = 0
    sr_tokens_out: int = 0
    struct_model_id: str = ""
    struct_tokens_in: int = 0
    struct_tokens_out: int = 0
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
                        sr_model_id         TEXT NOT NULL DEFAULT '',
                        sr_tokens_in        INTEGER NOT NULL DEFAULT 0,
                        sr_tokens_out       INTEGER NOT NULL DEFAULT 0,
                        struct_model_id     TEXT NOT NULL DEFAULT '',
                        struct_tokens_in    INTEGER NOT NULL DEFAULT 0,
                        struct_tokens_out   INTEGER NOT NULL DEFAULT 0,
                        status              TEXT NOT NULL
                    )
                    """
                )
                # Safe online migration for pre-Stage-3 SQLite files
                existing_cols = {
                    str(r["name"]) for r in conn.execute("PRAGMA table_info(usage_events)").fetchall()
                }
                for col, ddl in (
                    ("sr_model_id", "TEXT NOT NULL DEFAULT ''"),
                    ("sr_tokens_in", "INTEGER NOT NULL DEFAULT 0"),
                    ("sr_tokens_out", "INTEGER NOT NULL DEFAULT 0"),
                    ("struct_model_id", "TEXT NOT NULL DEFAULT ''"),
                    ("struct_tokens_in", "INTEGER NOT NULL DEFAULT 0"),
                    ("struct_tokens_out", "INTEGER NOT NULL DEFAULT 0"),
                ):
                    if col not in existing_cols:
                        conn.execute(f"ALTER TABLE usage_events ADD COLUMN {col} {ddl}")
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
                        stage_b_used, bedrock_tokens_in, bedrock_tokens_out,
                        sr_model_id, sr_tokens_in, sr_tokens_out,
                        struct_model_id, struct_tokens_in, struct_tokens_out,
                        status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        str(event.sr_model_id or ""),
                        max(0, int(event.sr_tokens_in)),
                        max(0, int(event.sr_tokens_out)),
                        str(event.struct_model_id or ""),
                        max(0, int(event.struct_tokens_in)),
                        max(0, int(event.struct_tokens_out)),
                        event.status,
                    ),
                )
                conn.commit()
                return cur.rowcount == 1

    def summarize_tenant(self, tenant_slug: str, month_prefix: Optional[str] = None) -> Dict[str, Any]:
        """Aggregate zero-PHI completed jobs, minutes, and per-model Bedrock tokens for a tenant."""
        query = (
            "SELECT COUNT(*) AS jobs, COALESCE(SUM(audio_duration_sec), 0.0) AS total_sec, "
            "COALESCE(SUM(stage_b_used), 0) AS stage_b_jobs, "
            "COALESCE(SUM(bedrock_tokens_in), 0) AS tokens_in, "
            "COALESCE(SUM(bedrock_tokens_out), 0) AS tokens_out, "
            "COALESCE(SUM(sr_tokens_in), 0) AS sr_in, "
            "COALESCE(SUM(sr_tokens_out), 0) AS sr_out, "
            "COALESCE(SUM(struct_tokens_in), 0) AS struct_in, "
            "COALESCE(SUM(struct_tokens_out), 0) AS struct_out "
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
            "smart_review_tokens_in": int(row["sr_in"]) if row else 0,
            "smart_review_tokens_out": int(row["sr_out"]) if row else 0,
            "structuring_tokens_in": int(row["struct_in"]) if row else 0,
            "structuring_tokens_out": int(row["struct_out"]) if row else 0,
        }


class DynamoDBUsageMeter:
    """Durable zero-PHI UsageMeterBackend backed by AWS DynamoDB (`attribute_not_exists(job_id)`)."""

    def __init__(self, table_name: str, region: Optional[str] = None, table_resource: Any = None) -> None:
        self.table_name = table_name
        self.region = region or os.environ.get("AWS_REGION", "us-east-1")
        if table_resource is not None:
            self._table = table_resource
        else:
            import boto3  # lazy import so local dev has zero extra requirement
            self._table = boto3.resource("dynamodb", region_name=self.region).Table(table_name)

    def record_event(self, event: UsageEvent) -> bool:
        if event.status != "done":
            return False
        from decimal import Decimal
        item = {
            "job_id": event.job_id,
            "recorded_at": event.recorded_at,
            "tenant_slug": event.tenant_slug,
            "doctor_id": event.doctor_id,
            "audio_duration_sec": Decimal(str(round(max(0.0, float(event.audio_duration_sec)), 2))),
            "duration_source": event.duration_source,
            "resolved_model_id": event.resolved_model_id,
            "stage_b_used": bool(event.stage_b_used),
            "bedrock_tokens_in": max(0, int(event.bedrock_tokens_in)),
            "bedrock_tokens_out": max(0, int(event.bedrock_tokens_out)),
            "sr_model_id": str(event.sr_model_id or ""),
            "sr_tokens_in": max(0, int(event.sr_tokens_in)),
            "sr_tokens_out": max(0, int(event.sr_tokens_out)),
            "struct_model_id": str(event.struct_model_id or ""),
            "struct_tokens_in": max(0, int(event.struct_tokens_in)),
            "struct_tokens_out": max(0, int(event.struct_tokens_out)),
            "status": event.status,
        }
        try:
            self._table.put_item(
                Item=item,
                ConditionExpression="attribute_not_exists(job_id)",
            )
            return True
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
            if code == "ConditionalCheckFailedException" or type(exc).__name__ == "ConditionalCheckFailedException":
                return False
            raise

    def summarize_tenant(self, tenant_slug: str, month_prefix: Optional[str] = None) -> Dict[str, Any]:
        # Production dashboards should query a GSI on (tenant_slug, recorded_at).
        key_expr = "tenant_slug = :t" + (" AND begins_with(recorded_at, :m)" if month_prefix else "")
        expr_vals = {":t": tenant_slug, **({":m": month_prefix} if month_prefix else {})}
        items: List[Dict[str, Any]] = []
        last_key: Optional[Dict[str, Any]] = None
        while True:
            query_kwargs: Dict[str, Any] = {
                "IndexName": "tenant_slug-recorded_at-index",
                "KeyConditionExpression": key_expr,
                "ExpressionAttributeValues": expr_vals,
            }
            if last_key is not None:
                query_kwargs["ExclusiveStartKey"] = last_key
            resp = self._table.query(**query_kwargs)
            items.extend(resp.get("Items") or [])
            last_key = resp.get("LastEvaluatedKey")
            if not last_key:
                break
        done_items = [i for i in items if i.get("status") == "done"]
        total_sec = sum(float(i.get("audio_duration_sec", 0)) for i in done_items)
        return {
            "tenant_slug": tenant_slug,
            "month": month_prefix or "all",
            "completed_jobs": len(done_items),
            "audio_duration_sec": round(total_sec, 2),
            "audio_minutes": round(total_sec / 60.0, 2),
            "stage_b_jobs": sum(1 for i in done_items if i.get("stage_b_used")),
            "bedrock_tokens_in": sum(int(i.get("bedrock_tokens_in", 0)) for i in done_items),
            "bedrock_tokens_out": sum(int(i.get("bedrock_tokens_out", 0)) for i in done_items),
            "smart_review_tokens_in": sum(int(i.get("sr_tokens_in", 0)) for i in done_items),
            "smart_review_tokens_out": sum(int(i.get("sr_tokens_out", 0)) for i in done_items),
            "structuring_tokens_in": sum(int(i.get("struct_tokens_in", 0)) for i in done_items),
            "structuring_tokens_out": sum(int(i.get("struct_tokens_out", 0)) for i in done_items),
        }


class PostgresUsageMeter:
    """Durable zero-PHI UsageMeterBackend backed by RDS PostgreSQL (`ON CONFLICT (job_id) DO NOTHING`)."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self._init_schema()

    def _connect(self):
        import psycopg  # lazy optional dep
        return psycopg.connect(self.dsn)

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS usage_events (
                        job_id              TEXT PRIMARY KEY,
                        recorded_at         TIMESTAMPTZ NOT NULL,
                        tenant_slug         TEXT NOT NULL,
                        doctor_id           TEXT NOT NULL,
                        audio_duration_sec  DOUBLE PRECISION NOT NULL,
                        duration_source     TEXT NOT NULL,
                        resolved_model_id   TEXT NOT NULL,
                        stage_b_used        BOOLEAN NOT NULL DEFAULT FALSE,
                        bedrock_tokens_in   INTEGER NOT NULL DEFAULT 0,
                        bedrock_tokens_out  INTEGER NOT NULL DEFAULT 0,
                        sr_model_id         TEXT NOT NULL DEFAULT '',
                        sr_tokens_in        INTEGER NOT NULL DEFAULT 0,
                        sr_tokens_out       INTEGER NOT NULL DEFAULT 0,
                        struct_model_id     TEXT NOT NULL DEFAULT '',
                        struct_tokens_in    INTEGER NOT NULL DEFAULT 0,
                        struct_tokens_out   INTEGER NOT NULL DEFAULT 0,
                        status              TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_usage_tenant_recorded
                        ON usage_events (tenant_slug, recorded_at DESC);
                    """
                )
            conn.commit()

    def record_event(self, event: UsageEvent) -> bool:
        if event.status != "done":
            return False
        with closing(self._connect()) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO usage_events (
                        job_id, recorded_at, tenant_slug, doctor_id,
                        audio_duration_sec, duration_source, resolved_model_id,
                        stage_b_used, bedrock_tokens_in, bedrock_tokens_out,
                        sr_model_id, sr_tokens_in, sr_tokens_out,
                        struct_model_id, struct_tokens_in, struct_tokens_out,
                        status
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (job_id) DO NOTHING
                    """,
                    (
                        event.job_id,
                        event.recorded_at,
                        event.tenant_slug,
                        event.doctor_id,
                        round(max(0.0, float(event.audio_duration_sec)), 2),
                        event.duration_source,
                        event.resolved_model_id,
                        bool(event.stage_b_used),
                        max(0, int(event.bedrock_tokens_in)),
                        max(0, int(event.bedrock_tokens_out)),
                        str(event.sr_model_id or ""),
                        max(0, int(event.sr_tokens_in)),
                        max(0, int(event.sr_tokens_out)),
                        str(event.struct_model_id or ""),
                        max(0, int(event.struct_tokens_in)),
                        max(0, int(event.struct_tokens_out)),
                        event.status,
                    ),
                )
                inserted = cur.rowcount == 1
            conn.commit()
            return inserted

    def summarize_tenant(self, tenant_slug: str, month_prefix: Optional[str] = None) -> Dict[str, Any]:
        sql = (
            "SELECT COUNT(*), COALESCE(SUM(audio_duration_sec), 0.0), "
            "COALESCE(SUM(CASE WHEN stage_b_used THEN 1 ELSE 0 END), 0), "
            "COALESCE(SUM(bedrock_tokens_in), 0), COALESCE(SUM(bedrock_tokens_out), 0), "
            "COALESCE(SUM(sr_tokens_in), 0), COALESCE(SUM(sr_tokens_out), 0), "
            "COALESCE(SUM(struct_tokens_in), 0), COALESCE(SUM(struct_tokens_out), 0) "
            "FROM usage_events WHERE tenant_slug = %s AND status = 'done'"
        )
        params: List[Any] = [tenant_slug]
        if month_prefix:
            sql += " AND to_char(recorded_at AT TIME ZONE 'UTC', 'YYYY-MM') = %s"
            params.append(month_prefix)
        with closing(self._connect()) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                row = cur.fetchone()
        total_sec = float(row[1]) if row else 0.0
        return {
            "tenant_slug": tenant_slug,
            "month": month_prefix or "all",
            "completed_jobs": int(row[0]) if row else 0,
            "audio_duration_sec": round(total_sec, 2),
            "audio_minutes": round(total_sec / 60.0, 2),
            "stage_b_jobs": int(row[2]) if row else 0,
            "bedrock_tokens_in": int(row[3]) if row else 0,
            "bedrock_tokens_out": int(row[4]) if row else 0,
            "smart_review_tokens_in": int(row[5]) if row else 0,
            "smart_review_tokens_out": int(row[6]) if row else 0,
            "structuring_tokens_in": int(row[7]) if row else 0,
            "structuring_tokens_out": int(row[8]) if row else 0,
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


def _read_usage_pair(u: Any) -> Tuple[int, int]:
    if not isinstance(u, dict):
        return 0, 0
    in_val = u.get("input_tokens") if u.get("input_tokens") is not None else u.get("inputTokens")
    out_val = u.get("output_tokens") if u.get("output_tokens") is not None else u.get("outputTokens")
    return max(0, int(in_val or 0)), max(0, int(out_val or 0))


def _extract_bedrock_usage_split(result: Dict[str, Any]) -> Dict[str, Any]:
    sr_model = ""
    sr_in = sr_out = 0
    sr = result.get("smart_review")
    if isinstance(sr, dict):
        sr_model = str(sr.get("model_id") or "")
        sr_in, sr_out = _read_usage_pair(sr.get("usage"))

    struct_model = ""
    struct_in = struct_out = 0
    doc = result.get("document")
    if isinstance(doc, dict):
        st = doc.get("structured") or {}
        if isinstance(st, dict):
            struct_model = str(st.get("model_used") or st.get("model_id") or "")
            struct_in, struct_out = _read_usage_pair(st.get("usage"))

    return {
        "bedrock_tokens_in": sr_in + struct_in,
        "bedrock_tokens_out": sr_out + struct_out,
        "sr_model_id": sr_model,
        "sr_tokens_in": sr_in,
        "sr_tokens_out": sr_out,
        "struct_model_id": struct_model,
        "struct_tokens_in": struct_in,
        "struct_tokens_out": struct_out,
    }


def _extract_bedrock_tokens(result: Dict[str, Any]) -> Tuple[int, int]:
    split = _extract_bedrock_usage_split(result)
    return split["bedrock_tokens_in"], split["bedrock_tokens_out"]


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
    split = _extract_bedrock_usage_split(res)
    event = UsageEvent(
        job_id=job_id,
        recorded_at=datetime.now(timezone.utc).isoformat(),
        tenant_slug=tenant_slug,
        doctor_id=doctor_id,
        audio_duration_sec=dur_sec,
        duration_source=dur_src,
        resolved_model_id=resolved_model,
        stage_b_used=bool(stage_b_used or res.get("smart_review") or res.get("document")),
        bedrock_tokens_in=split["bedrock_tokens_in"],
        bedrock_tokens_out=split["bedrock_tokens_out"],
        sr_model_id=split["sr_model_id"],
        sr_tokens_in=split["sr_tokens_in"],
        sr_tokens_out=split["sr_tokens_out"],
        struct_model_id=split["struct_model_id"],
        struct_tokens_in=split["struct_tokens_in"],
        struct_tokens_out=split["struct_tokens_out"],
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


def create_default_usage_meter() -> Optional[UsageMeterBackend]:
    """Create configured UsageMeterBackend (sqlite default, or dynamodb / postgres for Stage 3)."""
    enabled = os.environ.get("SCRIBIN_USAGE_METER_ENABLED", "true").strip().lower()
    if enabled in ("0", "false", "no"):
        return None
    backend = os.environ.get("SCRIBIN_USAGE_BACKEND", "sqlite").strip().lower()
    try:
        if backend == "dynamodb":
            table = os.environ.get("SCRIBIN_USAGE_DYNAMODB_TABLE", "").strip()
            if not table:
                logger.warning("SCRIBIN_USAGE_BACKEND=dynamodb requires SCRIBIN_USAGE_DYNAMODB_TABLE.")
                return None
            return DynamoDBUsageMeter(table_name=table)
        if backend == "postgres":
            dsn = os.environ.get("SCRIBIN_USAGE_POSTGRES_DSN", "").strip()
            if not dsn:
                logger.warning("SCRIBIN_USAGE_BACKEND=postgres requires SCRIBIN_USAGE_POSTGRES_DSN.")
                return None
            return PostgresUsageMeter(dsn=dsn)
        raw_path = os.environ.get("SCRIBIN_USAGE_DB_PATH", "").strip()
        path = Path(raw_path) if raw_path else DEFAULT_USAGE_DB_PATH
        return SQLiteUsageMeter(path)
    except Exception as exc:
        logger.warning("Could not initialize UsageMeter (%s: %s); metering disabled.", backend, type(exc).__name__)
        return None
