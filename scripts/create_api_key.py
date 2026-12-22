"""
scripts/create_api_key.py: Generate a per-client ScribinAI API key and its SHA-256 hash record.

Prints the raw key ONCE to hand securely to the US client backend. Only the SHA-256 hash
record is written to the optional JSON file (chmod 600 on POSIX) or printed for EC2 .env /
AWS Secrets Manager.

Usage:
  python scripts/create_api_key.py --client-id clinic_us_east
  python scripts/create_api_key.py --client-id clinic_us_east --rpm 120 --doctors GENERAL,DC-22089_clean_v2
  python scripts/create_api_key.py --client-id clinic_us_east --out-json api_keys.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import sys
from pathlib import Path
from typing import Any, Dict, List

SAFE_CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{1,63}$")


def generate_key_pair(
    client_id: str,
    *,
    env: str = "live",
    rate_limit_rpm: int = 60,
    allowed_doctors: List[str] | None = None,
) -> tuple[str, Dict[str, Any]]:
    cid = client_id.strip()
    if not SAFE_CLIENT_ID_RE.match(cid):
        raise ValueError(
            f"Invalid client_id '{client_id}'. Use 2-64 chars matching [A-Za-z0-9._-] starting with alphanumeric."
        )
    if env not in ("live", "test"):
        raise ValueError("env must be 'live' or 'test'.")
    if rate_limit_rpm < 0:
        raise ValueError("rate_limit_rpm must be >= 0.")

    raw_key = f"sk_{env}_{secrets.token_hex(32)}"
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
    record: Dict[str, Any] = {
        "client_id": cid,
        "sha256": digest,
        "active": True,
        "rate_limit_rpm": int(rate_limit_rpm),
    }
    if allowed_doctors:
        cleaned = [d.strip() for d in allowed_doctors if d.strip()]
        if cleaned:
            record["allowed_doctors"] = cleaned
    return raw_key, record


def append_hash_record(out_path: Path, record: Dict[str, Any]) -> None:
    existing: List[Dict[str, Any]] = []
    if out_path.is_file():
        loaded = json.loads(out_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            existing = loaded
        elif isinstance(loaded, dict) and isinstance(loaded.get("keys"), list):
            existing = list(loaded["keys"])
        else:
            raise ValueError(f"Unsupported existing JSON format in {out_path}")
    existing.append(record)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(out_path, 0o600)
    except OSError:
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate a hashed per-client ScribinAI API key.")
    ap.add_argument("--client-id", required=True, help="Unique client identifier (e.g. clinic_us_east).")
    ap.add_argument("--env", choices=("live", "test"), default="live")
    ap.add_argument("--rpm", type=int, default=60, help="Per-client requests per minute (0 = unlimited).")
    ap.add_argument("--doctors", default="", help="Optional comma-separated allowed doctor_id list.")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON keys file to append hash record.")
    args = ap.parse_args()

    doctors = [d.strip() for d in args.doctors.split(",") if d.strip()] if args.doctors else None
    try:
        raw_key, record = generate_key_pair(
            args.client_id,
            env=args.env,
            rate_limit_rpm=args.rpm,
            allowed_doctors=doctors,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.out_json is not None:
        append_hash_record(args.out_json, record)

    print("=== RAW API KEY (SAVE THIS NOW — NOT STORED) ===")
    print(raw_key)
    print("\n=== HASH RECORD (FOR EC2 .env / AWS SECRETS MANAGER) ===")
    print(json.dumps(record, indent=2))
    print("\n=== SINGLE-LINE ENV SNIPPET ===")
    print(f"SCRIBIN_API_KEYS='{json.dumps([record])}'")
    if args.out_json is not None:
        print(f"\nAppended hash record (not raw key) to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
