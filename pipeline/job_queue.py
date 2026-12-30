"""
pipeline/job_queue.py: Async two-stage job queue with Fast/Long lanes, WFQ fairness, SSE, and TTL purge.

Design:
  1. `JobQueueBackend` Protocol defines the exact contract so Phase 3 can swap in
     `RedisSQSJobQueue` without changing FastAPI routes or clinic API contracts.
  2. `InMemoryJobQueue` runs locally at $0 with:
       - Two priority lanes (`fast` vs `long`) using `FAST_BURST_RATIO = 4` anti-starvation.
       - Per-`(tenant_slug, doctor_id)` round-robin Weighted Fair Queueing (WFQ) inside each lane.
       - Bounded queue depth (`SCRIBIN_MAX_QUEUE_DEPTH`) raising `QueueFullError` (HTTP 503).
       - Optional decoupled Stage B CPU/network runner (LLM Smart Review / Structuring / .docx)
         that executes AFTER Stage A unlinks temp audio in `finally` and releases the GPU worker.
       - Strict `tenant_slug` isolation on every lookup (`None` -> HTTP 404).
       - Zero-PHI sanitized error strings and TTL auto-purge.
"""
from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Protocol, Set, Tuple

logger = logging.getLogger(__name__)

TERMINAL_STATES = frozenset({"done", "failed", "cancelled"})
FAST_BURST_RATIO = 4


class QueueFullError(RuntimeError):
    """Raised when the job queue is at max capacity (maps to HTTP 503)."""


class JobQueueBackend(Protocol):
    """Pluggable queue interface (Phase 1: InMemoryJobQueue, Phase 3: RedisSQSJobQueue)."""

    def submit(
        self,
        *,
        tenant_slug: str,
        client_id: str,
        doctor_id: str,
        lane: str,
        filename: str,
        audio_path: Optional[str],
        size_bytes: int,
        duration_sec: Optional[float],
        lane_reason: str,
        params: Dict[str, Any],
        stage_b_params: Optional[Dict[str, Any]] = None,
        s3_key: Optional[str] = None,
        model_id: str = "",
        webhook_url: Optional[str] = None,
        client_job_ref: str = "",
        batch_id: str = "",
    ) -> "JobRecord": ...

    def mark_stage(self, job_id: str, stage: str) -> None: ...

    def get_status(self, job_id: str, tenant_slug: str) -> Optional[Dict[str, Any]]: ...

    def get_result(self, job_id: str, tenant_slug: str) -> Optional[Tuple[str, Any]]: ...

    def subscribe(self, job_id: str, tenant_slug: str) -> Optional[Tuple[asyncio.Queue, List[Dict[str, Any]]]]: ...

    def unsubscribe(self, job_id: str, q: asyncio.Queue) -> None: ...

    def delete(self, job_id: str, tenant_slug: str) -> Optional[bool]: ...

    def purge_expired(self, max_age_minutes: float) -> int: ...

    def metrics(self) -> Dict[str, Any]: ...


@dataclass
class JobRecord:
    job_id: str
    tenant_slug: str
    client_id: str
    doctor_id: str
    lane: str
    filename: str
    audio_path: Optional[str]
    size_bytes: int
    duration_sec: Optional[float]
    lane_reason: str
    params: Dict[str, Any] = field(default_factory=dict)
    stage_b_params: Optional[Dict[str, Any]] = None
    s3_key: Optional[str] = None
    model_id: str = ""
    webhook_url: Optional[str] = None
    client_job_ref: str = ""
    batch_id: str = ""
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    stage_b_started_at: Optional[float] = None
    finished_at: Optional[float] = None
    error: str = ""
    result: Optional[Dict[str, Any]] = None

    @property
    def fair_key(self) -> Tuple[str, str]:
        return (self.tenant_slug, (self.doctor_id or "").strip().upper())

    def to_status_dict(self, queue_position: Optional[int] = None) -> Dict[str, Any]:
        """Return zero-PHI status payload (never includes `audio_path` or raw transcript)."""
        queue_wait_sec = None
        if self.started_at is not None:
            queue_wait_sec = round(max(0.0, self.started_at - self.created_at), 3)
        elif self.status == "queued":
            queue_wait_sec = round(max(0.0, time.time() - self.created_at), 3)

        processing_sec = None
        if self.started_at is not None:
            end_t = self.finished_at if self.finished_at is not None else time.time()
            processing_sec = round(max(0.0, end_t - self.started_at), 3)

        stage = self.status
        est_a = (
            max(6.0, (float(self.duration_sec) / 60.0) * 1.2 + 4.0)
            if (self.duration_sec is not None and float(self.duration_sec) > 0)
            else 18.0
        )
        est_b = 14.0 if self.stage_b_params else 0.0
        eta_sec = None
        if self.status == "queued":
            q_pos = max(1, int(queue_position or 1))
            progress_pct = 5
            stage_label = f"Queued (#{q_pos})"
            eta_sec = round(est_a * q_pos + est_b, 1)
        elif self.status == "transcribing":
            elapsed_a = max(0.0, time.time() - (self.started_at or time.time()))
            frac = min(0.96, elapsed_a / est_a)
            progress_pct = int(round(10 + 52 * frac))
            stage_label = "Transcribing audio…"
            eta_sec = round(max(1.0, (est_a - elapsed_a) + est_b), 1)
        elif self.status == "reviewing":
            elapsed_b = max(0.0, time.time() - (self.stage_b_started_at or time.time()))
            frac = min(0.95, elapsed_b / 8.0)
            progress_pct = int(round(68 + 12 * frac))
            stage_label = "Medical term review…"
            eta_sec = round(max(1.0, 8.0 - elapsed_b), 1)
        elif self.status == "structuring":
            elapsed_b = max(0.0, time.time() - (self.stage_b_started_at or time.time()))
            frac = min(0.95, elapsed_b / 14.0)
            progress_pct = int(round(74 + 20 * frac))
            stage_label = "Building .docx note…"
            eta_sec = round(max(1.0, 14.0 - elapsed_b), 1)
        elif self.status == "done":
            progress_pct = 100
            stage_label = "Complete"
            eta_sec = 0.0
        elif self.status == "failed":
            progress_pct = 0
            stage_label = "Failed"
        elif self.status == "cancelled":
            progress_pct = 0
            stage_label = "Cancelled"
        else:
            progress_pct = 10
            stage_label = self.status.replace("_", " ").capitalize()

        out: Dict[str, Any] = {
            "job_id": self.job_id,
            "doctor_id": self.doctor_id,
            "model_id": self.model_id or self.doctor_id,
            "lane": self.lane,
            "lane_reason": self.lane_reason,
            "duration_sec": self.duration_sec,
            "status": self.status,
            "stage": stage,
            "stage_label": stage_label,
            "progress_pct": progress_pct,
            "eta_sec": eta_sec,
            "queue_position": queue_position if self.status == "queued" else 0,
            "queue_wait_sec": queue_wait_sec,
            "processing_sec": processing_sec,
            "has_stage_b": bool(self.stage_b_params),
            "client_job_ref": self.client_job_ref,
            "batch_id": self.batch_id,
            "created_at": round(self.created_at, 3),
            "started_at": round(self.started_at, 3) if self.started_at is not None else None,
            "finished_at": round(self.finished_at, 3) if self.finished_at is not None else None,
            "error": self.error,
        }
        return out


class _FairLaneQueue:
    """Round-robin Weighted Fair Queue across active (tenant_slug, doctor_id) keys."""

    def __init__(self) -> None:
        self._rr_keys: Deque[Tuple[str, str]] = deque()
        self._active_keys: Set[Tuple[str, str]] = set()
        self._buckets: Dict[Tuple[str, str], Deque[str]] = {}

    def push(self, fair_key: Tuple[str, str], job_id: str) -> None:
        bucket = self._buckets.get(fair_key)
        if bucket is None:
            bucket = deque()
            self._buckets[fair_key] = bucket
        bucket.append(job_id)
        if fair_key not in self._active_keys:
            self._active_keys.add(fair_key)
            self._rr_keys.append(fair_key)

    def pop(self) -> Optional[str]:
        while self._rr_keys:
            key = self._rr_keys.popleft()
            bucket = self._buckets.get(key)
            if not bucket:
                self._active_keys.discard(key)
                self._buckets.pop(key, None)
                continue
            job_id = bucket.popleft()
            if bucket:
                self._rr_keys.append(key)
            else:
                self._active_keys.discard(key)
                self._buckets.pop(key, None)
            return job_id
        return None

    def remove(self, job_id: str) -> bool:
        for key, bucket in list(self._buckets.items()):
            try:
                bucket.remove(job_id)
            except ValueError:
                continue
            if not bucket:
                self._active_keys.discard(key)
                self._buckets.pop(key, None)
            return True
        return False

    def __len__(self) -> int:
        return sum(len(b) for b in self._buckets.values())

    def ordered_ids(self) -> List[str]:
        """Snapshot approximate dispatch order without mutating queue state."""
        out: List[str] = []
        buckets_copy = {k: list(v) for k, v in self._buckets.items()}
        rr = list(self._rr_keys)
        round_idx = 0
        while True:
            added = False
            for k in rr:
                lst = buckets_copy.get(k)
                if lst and round_idx < len(lst):
                    out.append(lst[round_idx])
                    added = True
            if not added:
                break
            round_idx += 1
        return out


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes")


def _env_int(name: str, default: int, minimum: int = 1, maximum: int = 1024) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, min(maximum, int(raw)))
    except ValueError:
        return default


def _env_float(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, float(raw))
    except ValueError:
        return default


def _safe_unlink(path: Optional[str]) -> None:
    if path and os.path.exists(path):
        try:
            os.unlink(path)
        except OSError:
            pass


def build_fake_stage_a_result(job: JobRecord) -> Dict[str, Any]:
    """Deterministic zero-PHI mock Stage A output matching /api/transcribe JSON shape."""
    dur = job.duration_sec if (job.duration_sec is not None and job.duration_sec > 0) else 12.0
    txt = (
        "Follow-up visit. Patient reports improved symptoms after physical therapy. "
        "No known drug allergies. Strength is 5/5 bilaterally."
    )
    return {
        "doctor_id": job.doctor_id,
        "resolved_model_id": "FAKE_WORKER",
        "used_general_fallback": False,
        "backend": "fake_worker",
        "model_source": "fake_worker",
        "device": "cpu",
        "compute_type": "mock",
        "audio_duration_sec": round(dur, 2),
        "processing_sec": round(_env_float("SCRIBIN_FAKE_WORKER_SEC", 0.5, 0.0), 3),
        "realtime_factor": 0.05,
        "num_chunks": 1,
        "raw_text": txt,
        "clean_text": txt,
        "header": {"found": False, "patient_name": "", "visit_date": "", "visit_tag": ""},
        "body_text": txt,
        "segments": [
            {"index": 0, "start_sec": 0.0, "end_sec": round(min(dur, 12.0), 2), "raw": txt, "clean": txt, "avg_word_conf": 0.99}
        ],
        "audit_log": [],
        "review_flags": [],
        "low_conf_spans": [],
        "n_best_segments": [],
        "filename": job.filename,
        "filename_meta": {},
        "detected_references": [],
    }


class InMemoryJobQueue:
    """Thread-safe single-node async queue with WFQ lanes, Stage A->B decoupling, and SSE."""

    def __init__(
        self,
        stage_a_runner: Optional[Callable[[JobRecord], Dict[str, Any]]] = None,
        stage_b_runner: Optional[Callable[[JobRecord, Dict[str, Any]], Dict[str, Any]]] = None,
        error_sanitizer: Optional[Callable[[BaseException], str]] = None,
        on_job_done: Optional[Callable[[JobRecord, Dict[str, Any]], None]] = None,
        on_job_failed: Optional[Callable[[JobRecord, str], None]] = None,
        *,
        worker_threads: Optional[int] = None,
        stage_b_threads: Optional[int] = None,
        max_queue_depth: Optional[int] = None,
        fast_burst_ratio: int = FAST_BURST_RATIO,
        fake_worker: Optional[bool] = None,
        fake_worker_sec: Optional[float] = None,
    ) -> None:
        self._stage_a_runner = stage_a_runner
        self._stage_b_runner = stage_b_runner
        self._error_sanitizer = error_sanitizer
        self._on_job_done = on_job_done
        self._on_job_failed = on_job_failed
        self._worker_threads_cfg = worker_threads
        self._stage_b_threads_cfg = stage_b_threads
        self._max_queue_depth_cfg = max_queue_depth
        self._fast_burst_ratio = max(1, int(fast_burst_ratio))
        self._fake_worker_cfg = fake_worker
        self._fake_worker_sec_cfg = fake_worker_sec

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._stage_b_cv = threading.Condition(self._lock)

        self._jobs: Dict[str, JobRecord] = {}
        self._fast_lane = _FairLaneQueue()
        self._long_lane = _FairLaneQueue()
        self._bulk_lane = _FairLaneQueue()
        self._stage_b_queue: Deque[Tuple[str, Dict[str, Any]]] = deque()
        self._fast_streak = 0
        self._live_streak = 0

        self._subscribers: Dict[str, List[Tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = {}
        self._workers: List[threading.Thread] = []
        self._stage_b_workers: List[threading.Thread] = []
        self._running = False
        self._active_stage_a = 0
        self._active_stage_b = 0
        self._completed_count = 0
        self._failed_count = 0

    @property
    def is_fake_worker(self) -> bool:
        if self._fake_worker_cfg is not None:
            return self._fake_worker_cfg
        return _env_bool("SCRIBIN_FAKE_WORKER", False)

    @property
    def fake_worker_sec(self) -> float:
        if self._fake_worker_sec_cfg is not None:
            return max(0.0, float(self._fake_worker_sec_cfg))
        return _env_float("SCRIBIN_FAKE_WORKER_SEC", 0.5, 0.0)

    @property
    def max_queue_depth(self) -> int:
        if self._max_queue_depth_cfg is not None:
            return max(1, int(self._max_queue_depth_cfg))
        return _env_int("SCRIBIN_MAX_QUEUE_DEPTH", 64, 1, 4096)

    def _sanitize(self, exc: BaseException) -> str:
        if self._error_sanitizer is not None:
            try:
                return str(self._error_sanitizer(exc))
            except Exception:
                pass
        return type(exc).__name__

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            n_a = (
                max(1, int(self._worker_threads_cfg))
                if self._worker_threads_cfg is not None
                else _env_int("SCRIBIN_WORKER_THREADS", 1, 1, 16)
            )
            n_b = (
                max(1, int(self._stage_b_threads_cfg))
                if self._stage_b_threads_cfg is not None
                else _env_int("SCRIBIN_STAGE_B_THREADS", 4, 1, 32)
            )
            for i in range(n_a):
                t = threading.Thread(target=self._stage_a_loop, name=f"scribin-asr-{i}", daemon=True)
                t.start()
                self._workers.append(t)
            for i in range(n_b):
                t = threading.Thread(target=self._stage_b_loop, name=f"scribin-stageb-{i}", daemon=True)
                t.start()
                self._stage_b_workers.append(t)

    def stop(self, timeout_sec: float = 5.0) -> None:
        leftover_paths: List[str] = []
        with self._lock:
            if not self._running:
                return
            self._running = False
            self._cv.notify_all()
            self._stage_b_cv.notify_all()
            for job in self._jobs.values():
                if job.status == "queued" and job.audio_path:
                    leftover_paths.append(job.audio_path)
                    job.audio_path = None
            workers = list(self._workers) + list(self._stage_b_workers)
            self._workers.clear()
            self._stage_b_workers.clear()

        for t in workers:
            t.join(timeout=timeout_sec)
        for p in leftover_paths:
            _safe_unlink(p)

    def _notify_locked(self, job: JobRecord) -> None:
        subs = list(self._subscribers.get(job.job_id, ()))
        if not subs:
            return
        payload = job.to_status_dict(queue_position=self._queue_pos_locked(job))
        is_terminal = job.status in TERMINAL_STATES
        for loop, q in subs:
            def _push(_q=q, _p=payload, _term=is_terminal):
                try:
                    _q.put_nowait(_p)
                    if _term:
                        _q.put_nowait(None)
                except asyncio.QueueFull:
                    pass
            try:
                loop.call_soon_threadsafe(_push)
            except RuntimeError:
                pass
        if is_terminal:
            self._subscribers.pop(job.job_id, None)

    def _queue_pos_locked(self, job: JobRecord) -> int:
        if job.status != "queued":
            return 0
        if job.lane == "fast":
            lane_q = self._fast_lane
        elif job.lane == "bulk":
            lane_q = self._bulk_lane
        else:
            lane_q = self._long_lane
        ordered = lane_q.ordered_ids()
        try:
            return ordered.index(job.job_id) + 1
        except ValueError:
            return 0

    def _pop_next_stage_a_locked(self) -> Optional[str]:
        has_fast = len(self._fast_lane) > 0
        has_long = len(self._long_lane) > 0
        has_bulk = len(self._bulk_lane) > 0
        if not has_fast and not has_long and not has_bulk:
            return None
        has_live = has_fast or has_long
        if has_live and (not has_bulk or self._live_streak < self._fast_burst_ratio):
            self._live_streak += 1
            if has_fast and (not has_long or self._fast_streak < self._fast_burst_ratio):
                self._fast_streak += 1
                return self._fast_lane.pop()
            self._fast_streak = 0
            return self._long_lane.pop()
        self._live_streak = 0
        return self._bulk_lane.pop()

    def submit(
        self,
        *,
        tenant_slug: str,
        client_id: str,
        doctor_id: str,
        lane: str,
        filename: str,
        audio_path: Optional[str],
        size_bytes: int,
        duration_sec: Optional[float],
        lane_reason: str,
        params: Dict[str, Any],
        stage_b_params: Optional[Dict[str, Any]] = None,
        s3_key: Optional[str] = None,
        model_id: str = "",
        webhook_url: Optional[str] = None,
        client_job_ref: str = "",
        batch_id: str = "",
    ) -> JobRecord:
        eff_lane = lane if lane in ("fast", "long", "bulk") else "long"
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        job = JobRecord(
            job_id=job_id,
            tenant_slug=tenant_slug,
            client_id=client_id,
            doctor_id=doctor_id,
            lane=eff_lane,
            filename=filename,
            audio_path=audio_path,
            size_bytes=int(size_bytes),
            duration_sec=duration_sec,
            lane_reason=lane_reason,
            params=dict(params),
            stage_b_params=dict(stage_b_params) if stage_b_params else None,
            s3_key=s3_key,
            model_id=(model_id or "").strip(),
            webhook_url=(webhook_url or "").strip() or None,
            client_job_ref=(client_job_ref or "").strip(),
            batch_id=(batch_id or "").strip(),
        )
        with self._lock:
            queued_total = len(self._fast_lane) + len(self._long_lane) + len(self._bulk_lane)
            if queued_total >= self.max_queue_depth:
                raise QueueFullError("Transcription queue is full; please retry shortly.")
            self._jobs[job_id] = job
            if eff_lane == "fast":
                self._fast_lane.push(job.fair_key, job_id)
            elif eff_lane == "bulk":
                self._bulk_lane.push(job.fair_key, job_id)
            else:
                self._long_lane.push(job.fair_key, job_id)
            self._notify_locked(job)
            self._cv.notify()
        return job

    def _stage_a_loop(self) -> None:
        while True:
            with self._cv:
                while (
                    self._running
                    and len(self._fast_lane) == 0
                    and len(self._long_lane) == 0
                    and len(self._bulk_lane) == 0
                ):
                    self._cv.wait(timeout=0.5)
                if not self._running:
                    return
                job_id = self._pop_next_stage_a_locked()
                if not job_id:
                    continue
                job = self._jobs.get(job_id)
                if job is None or job.status != "queued":
                    continue
                job.status = "transcribing"
                job.started_at = time.time()
                self._active_stage_a += 1
                audio_path = job.audio_path
                job.audio_path = None
                self._notify_locked(job)

            stage_a_result: Optional[Dict[str, Any]] = None
            err_msg = ""
            try:
                if self.is_fake_worker:
                    delay = self.fake_worker_sec
                    if delay > 0:
                        time.sleep(delay)
                    stage_a_result = build_fake_stage_a_result(job)
                elif self._stage_a_runner is not None:
                    # Pass audio_path via temporary copy in runner context
                    job_copy = JobRecord(
                        **{**job.__dict__, "audio_path": audio_path}
                    )
                    stage_a_result = self._stage_a_runner(job_copy)
                else:
                    raise RuntimeError("No Stage A transcription runner configured.")
            except Exception as exc:
                err_msg = self._sanitize(exc)
            finally:
                # Immediately delete temp PHI audio as soon as Stage A finishes
                _safe_unlink(audio_path)

            done_cb: Optional[Callable[[JobRecord, Dict[str, Any]], None]] = None
            done_snapshot: Optional[Tuple[JobRecord, Dict[str, Any]]] = None
            fail_cb: Optional[Callable[[JobRecord, str], None]] = None
            fail_snapshot: Optional[Tuple[JobRecord, str]] = None
            with self._lock:
                self._active_stage_a = max(0, self._active_stage_a - 1)
                cur = self._jobs.get(job_id)
                if cur is None or cur.status == "cancelled":
                    continue
                if err_msg:
                    cur.status = "failed"
                    cur.error = err_msg
                    cur.finished_at = time.time()
                    self._failed_count += 1
                    self._notify_locked(cur)
                    if self._on_job_failed is not None:
                        fail_cb = self._on_job_failed
                        fail_snapshot = (cur, err_msg)
                elif cur.stage_b_params and self._stage_b_runner is not None:
                    cur.status = "reviewing"
                    cur.stage_b_started_at = time.time()
                    self._stage_b_queue.append((job_id, stage_a_result or {}))
                    self._notify_locked(cur)
                    self._stage_b_cv.notify()
                else:
                    cur.status = "done"
                    cur.result = stage_a_result
                    cur.finished_at = time.time()
                    self._completed_count += 1
                    self._notify_locked(cur)
                    if self._on_job_done is not None:
                        done_cb = self._on_job_done
                        done_snapshot = (cur, stage_a_result or {})
            if done_cb is not None and done_snapshot is not None:
                try:
                    done_cb(done_snapshot[0], done_snapshot[1])
                except Exception as cb_exc:
                    logger.warning("on_job_done callback failed (non-fatal): %s", type(cb_exc).__name__)
            if fail_cb is not None and fail_snapshot is not None:
                try:
                    fail_cb(fail_snapshot[0], fail_snapshot[1])
                except Exception as cb_exc:
                    logger.warning("on_job_failed callback failed (non-fatal): %s", type(cb_exc).__name__)

    def _stage_b_loop(self) -> None:
        while True:
            with self._stage_b_cv:
                while self._running and not self._stage_b_queue:
                    self._stage_b_cv.wait(timeout=0.5)
                if not self._running:
                    return
                job_id, stage_a_result = self._stage_b_queue.popleft()
                job = self._jobs.get(job_id)
                if job is None or job.status == "cancelled":
                    continue
                self._active_stage_b += 1

            combined_result = dict(stage_a_result)
            err_msg = ""
            try:
                if self._stage_b_runner is not None:
                    stage_b_out = self._stage_b_runner(job, stage_a_result)
                    if isinstance(stage_b_out, dict):
                        combined_result.update(stage_b_out)
            except Exception as exc:
                err_msg = self._sanitize(exc)

            done_cb: Optional[Callable[[JobRecord, Dict[str, Any]], None]] = None
            done_snapshot: Optional[Tuple[JobRecord, Dict[str, Any]]] = None
            fail_cb: Optional[Callable[[JobRecord, str], None]] = None
            fail_snapshot: Optional[Tuple[JobRecord, str]] = None
            with self._lock:
                self._active_stage_b = max(0, self._active_stage_b - 1)
                cur = self._jobs.get(job_id)
                if cur is None or cur.status == "cancelled":
                    continue
                cur.finished_at = time.time()
                if err_msg:
                    cur.status = "failed"
                    cur.error = err_msg
                    self._failed_count += 1
                    if self._on_job_failed is not None:
                        fail_cb = self._on_job_failed
                        fail_snapshot = (cur, err_msg)
                else:
                    cur.status = "done"
                    cur.result = combined_result
                    self._completed_count += 1
                    if self._on_job_done is not None:
                        done_cb = self._on_job_done
                        done_snapshot = (cur, combined_result)
                self._notify_locked(cur)
            if done_cb is not None and done_snapshot is not None:
                try:
                    done_cb(done_snapshot[0], done_snapshot[1])
                except Exception as cb_exc:
                    logger.warning("on_job_done callback failed (non-fatal): %s", type(cb_exc).__name__)
            if fail_cb is not None and fail_snapshot is not None:
                try:
                    fail_cb(fail_snapshot[0], fail_snapshot[1])
                except Exception as cb_exc:
                    logger.warning("on_job_failed callback failed (non-fatal): %s", type(cb_exc).__name__)

    def mark_stage(self, job_id: str, stage: str) -> None:
        """Update an in-flight Stage B job's sub-stage (e.g. 'reviewing' -> 'structuring')."""
        with self._lock:
            cur = self._jobs.get(job_id)
            if cur is None or cur.status in TERMINAL_STATES:
                return
            cur.status = stage
            if stage == "structuring":
                cur.stage_b_started_at = time.time()
            self._notify_locked(cur)

    def get_status(self, job_id: str, tenant_slug: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.tenant_slug != tenant_slug:
                return None
            return job.to_status_dict(queue_position=self._queue_pos_locked(job))

    def get_result(self, job_id: str, tenant_slug: str) -> Optional[Tuple[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.tenant_slug != tenant_slug:
                return None
            if job.status == "done":
                return ("done", job.result)
            if job.status == "failed":
                return ("failed", job.error)
            if job.status == "cancelled":
                return ("cancelled", job.to_status_dict(queue_position=0))
            return (job.status, job.to_status_dict(queue_position=self._queue_pos_locked(job)))

    def subscribe(self, job_id: str, tenant_slug: str) -> Optional[Tuple[asyncio.Queue, List[Dict[str, Any]]]]:
        loop = asyncio.get_running_loop()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.tenant_slug != tenant_slug:
                return None
            q: asyncio.Queue = asyncio.Queue(maxsize=64)
            initial = [job.to_status_dict(queue_position=self._queue_pos_locked(job))]
            if job.status not in TERMINAL_STATES:
                self._subscribers.setdefault(job_id, []).append((loop, q))
            return q, initial

    def unsubscribe(self, job_id: str, q: asyncio.Queue) -> None:
        with self._lock:
            subs = self._subscribers.get(job_id)
            if not subs:
                return
            self._subscribers[job_id] = [(lp, sq) for (lp, sq) in subs if sq is not q]
            if not self._subscribers[job_id]:
                self._subscribers.pop(job_id, None)

    def delete(self, job_id: str, tenant_slug: str) -> Optional[bool]:
        audio_to_remove: Optional[str] = None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.tenant_slug != tenant_slug:
                return None
            if job.status == "queued":
                self._fast_lane.remove(job_id)
                self._long_lane.remove(job_id)
                self._bulk_lane.remove(job_id)
                job.status = "cancelled"
                job.finished_at = time.time()
                audio_to_remove = job.audio_path
                job.audio_path = None
                self._notify_locked(job)
            elif job.status in ("transcribing", "reviewing", "structuring"):
                job.status = "cancelled"
                job.finished_at = time.time()
                self._notify_locked(job)
            job.result = None
            self._jobs.pop(job_id, None)
        _safe_unlink(audio_to_remove)
        return True

    def purge_expired(self, max_age_minutes: float = 60.0) -> int:
        if max_age_minutes <= 0:
            return 0
        cutoff = time.time() - (max_age_minutes * 60.0)
        removed = 0
        with self._lock:
            expired_ids = [
                jid for jid, job in self._jobs.items()
                if job.status in TERMINAL_STATES and (job.finished_at or job.created_at) < cutoff
            ]
            for jid in expired_ids:
                job = self._jobs.pop(jid, None)
                if job is not None:
                    job.result = None
                    removed += 1
        return removed

    def metrics(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "fake_worker": self.is_fake_worker,
                "fast_queued": len(self._fast_lane),
                "long_queued": len(self._long_lane),
                "bulk_queued": len(self._bulk_lane),
                "stage_b_queued": len(self._stage_b_queue),
                "active_stage_a": self._active_stage_a,
                "active_stage_b": self._active_stage_b,
                "total_tracked": len(self._jobs),
                "completed_count": self._completed_count,
                "failed_count": self._failed_count,
                "max_queue_depth": self.max_queue_depth,
            }
