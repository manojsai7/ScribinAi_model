"""
verify_dataset.py: Validate S3-ready Hugging Face AudioFolder splits
(<dataset_dir>/{train,validation,test}/{metadata.csv,*.wav}).

Checks:
  - train/, validation/, and test/ folders exist with metadata.csv
  - 1-to-1 match between metadata.csv file_name entries and *.wav files on disk
  - Every .wav is 16 kHz, 1-channel mono, PCM_16, and <= 28.0 s (Whisper-compatible)
  - Zero empty transcripts, leftover XML tags, blank markers, footers, or fillers
  - Zero source_file leakage across train, validation, and test splits

Usage:
    python verify_dataset.py
    python verify_dataset.py --dataset-dir dataset/DC-22248/nov_2026
"""
import argparse
import os
import re
import sys

import pandas as pd
import soundfile as sf

DEFAULT_DATASET_DIR = os.path.join("dataset", "DC-22248", "nov_2026")
SPLITS = ("train", "validation", "test")
EXPECTED_SR = 16000
MAX_DUR = 28.0
FILLER_RE = re.compile(r"\b(?:um+|uh+|er+|eh+)\b", re.IGNORECASE)
FOOTER_RE = re.compile(r"(?:(?:[A-Z]{2,5})?/pmt|dictated\s+but\s+not\s+proof\s*read)", re.IGNORECASE)


def main():
    parser = argparse.ArgumentParser(description="Verify S3-ready AudioFolder train/validation/test splits.")
    parser.add_argument("--dataset-dir", default=DEFAULT_DATASET_DIR, help="Path to doctor/batch AudioFolder root")
    parser.add_argument("--allow-fillers", action="store_true", help="Do not flag um/uh/er/eh fillers")
    args = parser.parse_args()

    errors = []

    def err(msg):
        errors.append(msg)
        print(f"[ERROR] {msg}")

    if not os.path.isdir(args.dataset_dir):
        err(f"Missing dataset directory: {args.dataset_dir}")
        sys.exit(1)

    split_sources = {}
    split_doctors = set()
    total_clips = 0
    total_sec = 0.0

    for split in SPLITS:
        split_dir = os.path.join(args.dataset_dir, split)
        meta_path = os.path.join(split_dir, "metadata.csv")
        if not os.path.isdir(split_dir) or not os.path.isfile(meta_path):
            err(f"Missing {split_dir}/ or metadata.csv")
            continue

        df = pd.read_csv(meta_path, encoding="utf-8", dtype=str, keep_default_na=False)
        req_cols = {"file_name", "transcription", "duration", "source_file", "doctor_id"}
        if not req_cols <= set(df.columns):
            err(f"{meta_path} missing columns: {sorted(req_cols - set(df.columns))}")
            continue
        if df.empty:
            err(f"{meta_path} is empty")
            continue

        df["dur"] = pd.to_numeric(df["duration"], errors="coerce")
        if df["dur"].isna().any():
            err(f"Non-numeric duration values in {meta_path}")

        on_disk_wavs = {f for f in os.listdir(split_dir) if f.lower().endswith(".wav")}
        listed_wavs = set(df["file_name"])
        if listed_wavs != on_disk_wavs:
            err(f"{split}: {len(listed_wavs - on_disk_wavs)} missing on disk, {len(on_disk_wavs - listed_wavs)} unmapped")

        bad_fmt, empty_txt, tags, blanks, footers, fillers = [], [], [], [], [], []
        for _, r in df.iterrows():
            fname = r["file_name"]
            wav_path = os.path.join(split_dir, fname)
            if os.path.isfile(wav_path):
                info = sf.info(wav_path)
                if info.samplerate != EXPECTED_SR or info.channels != 1 or info.subtype != "PCM_16" or info.duration > MAX_DUR:
                    bad_fmt.append((fname, info.samplerate, info.channels, info.subtype, round(info.duration, 2)))

            txt = r["transcription"].strip()
            if not txt:
                empty_txt.append(fname)
            if "<" in txt or ">" in txt:
                tags.append(fname)
            if "___" in txt:
                blanks.append(fname)
            if FOOTER_RE.search(txt):
                footers.append(fname)
            if not args.allow_fillers and FILLER_RE.search(txt):
                fillers.append((fname, FILLER_RE.findall(txt)))

        if bad_fmt:
            err(f"{split}: {len(bad_fmt)} invalid wav(s), e.g. {bad_fmt[:3]}")
        if empty_txt:
            err(f"{split}: {len(empty_txt)} empty transcription(s), e.g. {empty_txt[:3]}")
        if tags:
            err(f"{split}: {len(tags)} leftover <tag>(s), e.g. {tags[:3]}")
        if blanks:
            err(f"{split}: {len(blanks)} blank marker(s), e.g. {blanks[:3]}")
        if footers:
            err(f"{split}: {len(footers)} footer(s), e.g. {footers[:3]}")
        if fillers:
            err(f"{split}: {len(fillers)} filler(s), e.g. {fillers[:3]}")

        split_sources[split] = set(df["source_file"])
        split_doctors |= set(df["doctor_id"])
        split_sec = float(df["dur"].sum())
        total_clips += len(df)
        total_sec += split_sec
        print(
            f"[{split:10s}] clips={len(df):4d} | sources={len(split_sources[split]):3d} | "
            f"{split_sec / 60.0:6.2f} min ({split_sec / 3600.0:.2f} hrs) | "
            f"dur={df['dur'].min():.2f}s..{df['dur'].max():.2f}s"
        )

    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if a in split_sources and b in split_sources:
            overlap = split_sources[a] & split_sources[b]
            if overlap:
                err(f"Source leakage between {a} and {b}: {len(overlap)} recording(s)")

    print(
        f"\nTotal: {total_clips} clips | doctors={sorted(split_doctors)} | "
        f"{total_sec / 60.0:.2f} min ({total_sec / 3600.0:.2f} hrs)"
    )
    print(f"{'FAILED: ' + str(len(errors)) + ' error(s)' if errors else 'OK: no errors'}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
