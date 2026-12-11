"""
restore.py: Restore quarantined audio + transcript pairs back to their original paths.

Usage:
    python restore.py --out_dir qc_out
    python restore.py --out_dir qc_out --dry_run
"""
import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description="Restore quarantined pairs from quarantine_manifest.json.")
    p.add_argument("--out_dir", required=True, type=Path, help="QC output directory containing quarantine_manifest.json")
    p.add_argument("--dry_run", action="store_true", help="Show what would be restored without moving files")
    args = p.parse_args()

    manifest_path = args.out_dir / "quarantine_manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"Missing {manifest_path}")

    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    restored = 0
    for item in entries:
        for q_key, o_key in (("quar_audio", "orig_audio"), ("quar_text", "orig_text")):
            q_str, o_str = item.get(q_key, ""), item.get(o_key, "")
            if not q_str or not o_str:
                continue
            qp, op = Path(q_str), Path(o_str)
            if not qp.exists():
                continue
            if args.dry_run:
                print(f"[DRY RUN] {qp} -> {op}")
            else:
                op.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(qp), str(op))
            restored += 1

    print(f"{'Would restore' if args.dry_run else 'Restored'} {restored} file(s).")


if __name__ == "__main__":
    main()
