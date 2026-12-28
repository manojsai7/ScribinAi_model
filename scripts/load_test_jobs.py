"""
scripts/load_test_jobs.py: Reusable zero-dependency burst load tester for /v1/jobs.

Usage (Phase 1 local $0 test with SCRIBIN_FAKE_WORKER=true):
    python scripts/load_test_jobs.py --url http://127.0.0.1:8000 --concurrency 25
"""
from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple


def _build_multipart(field_file: Tuple[str, bytes, str], fields: Dict[str, str]) -> Tuple[bytes, str]:
    boundary = f"----ScribinLoadTest{int(time.time() * 1000)}"
    chunks: List[bytes] = []
    for k, v in fields.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    fname, content, ctype = field_file
    chunks.append(
        (
            f"--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"file\"; filename=\"{fname}\"\r\n"
            f"Content-Type: {ctype}\r\n\r\n"
        ).encode("utf-8")
    )
    chunks.append(content)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _pct(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 3)


def main() -> int:
    ap = argparse.ArgumentParser(description="Burst load test for ScribinAI /v1/jobs.")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="Base server URL")
    ap.add_argument("--concurrency", type=int, default=25, help="Simultaneous job uploads")
    ap.add_argument("--api-key", default="", help="Optional Bearer API key")
    ap.add_argument("--lane", default="auto", choices=["auto", "fast", "long"])
    ap.add_argument("--timeout-sec", type=float, default=120.0)
    args = ap.parse_args()

    base = args.url.rstrip("/")
    headers_base = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    health_ms: List[float] = []
    stop_health = threading.Event()

    def _health_probe():
        while not stop_health.is_set():
            t0 = time.perf_counter()
            try:
                req = urllib.request.Request(f"{base}/api/health", headers=headers_base)
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    resp.read()
                health_ms.append((time.perf_counter() - t0) * 1000.0)
            except Exception:
                pass
            time.sleep(0.1)

    ht = threading.Thread(target=_health_probe, daemon=True)
    ht.start()

    def _run_one(i: int) -> Dict[str, object]:
        body, ctype = _build_multipart(
            (f"burst_{i}.wav", b"RIFF0000WAVEfmt ", "audio/wav"),
            {"doctor_id": f"DR_{i:02d}", "lane": args.lane},
        )
        req = urllib.request.Request(
            f"{base}/v1/jobs",
            data=body,
            headers={**headers_base, "Content-Type": ctype},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                code = resp.status
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return {"ok": False, "status_code": exc.code, "accept_ms": (time.perf_counter() - t0) * 1000.0}
        except Exception as exc:
            return {"ok": False, "status_code": 0, "error": str(exc)}

        accept_ms = (time.perf_counter() - t0) * 1000.0
        job_id = data["job_id"]
        deadline = time.time() + args.timeout_sec
        final_status: Optional[Dict[str, object]] = None
        while time.time() < deadline:
            sreq = urllib.request.Request(f"{base}/v1/jobs/{job_id}", headers=headers_base)
            with urllib.request.urlopen(sreq, timeout=10.0) as sresp:
                final_status = json.loads(sresp.read().decode("utf-8"))
            if final_status.get("status") in ("done", "failed", "cancelled"):
                break
            time.sleep(0.25)

        e2e_sec = time.perf_counter() - t0
        ok = bool(final_status and final_status.get("status") == "done")
        return {
            "ok": ok,
            "status_code": code,
            "accept_ms": accept_ms,
            "queue_wait_sec": float((final_status or {}).get("queue_wait_sec") or 0.0),
            "processing_sec": float((final_status or {}).get("processing_sec") or 0.0),
            "e2e_sec": e2e_sec,
        }

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        rows = list(ex.map(_run_one, range(args.concurrency)))

    stop_health.set()
    ht.join(timeout=2.0)

    ok_rows = [r for r in rows if r.get("ok")]
    status_hist: Dict[int, int] = {}
    for r in rows:
        sc = int(r.get("status_code", 0))
        status_hist[sc] = status_hist.get(sc, 0) + 1

    accept_vals = [float(r["accept_ms"]) for r in rows if "accept_ms" in r]
    qwait_vals = [float(r["queue_wait_sec"]) for r in ok_rows]
    proc_vals = [float(r["processing_sec"]) for r in ok_rows]
    e2e_vals = [float(r["e2e_sec"]) for r in ok_rows]

    summary = {
        "concurrency": args.concurrency,
        "succeeded": len(ok_rows),
        "failed": len(rows) - len(ok_rows),
        "status_histogram": status_hist,
        "accept_latency_ms": {"p50": _pct(accept_vals, 50), "p95": _pct(accept_vals, 95)},
        "queue_wait_sec": {"p50": _pct(qwait_vals, 50), "p95": _pct(qwait_vals, 95), "max": round(max(qwait_vals, default=0.0), 3)},
        "processing_sec": {"p50": _pct(proc_vals, 50), "p95": _pct(proc_vals, 95), "max": round(max(proc_vals, default=0.0), 3)},
        "end_to_end_sec": {"p50": _pct(e2e_vals, 50), "p95": _pct(e2e_vals, 95), "max": round(max(e2e_vals, default=0.0), 3)},
        "health_latency_ms": {
            "samples": len(health_ms),
            "avg": round(statistics.mean(health_ms), 2) if health_ms else 0.0,
            "p95": _pct(health_ms, 95),
        },
    }
    print(json.dumps(summary, indent=2))
    return 0 if len(ok_rows) == args.concurrency else 1


if __name__ == "__main__":
    raise SystemExit(main())
