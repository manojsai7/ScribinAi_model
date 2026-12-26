"""
prepare_doctor_dataset.py: End-to-end, low-RAM preparation pipeline for a new
doctor dataset directory into S3-ready Hugging Face AudioFolder splits:
  dataset/<doctor>/<batch>/{train,validation,test}/{metadata.csv, *.wav}
  outputs/qc/<doctor>/<batch>/{dataset_manifest.csv, qc_metrics.csv, ...}
  models/{adapters,merged}/<doctor>/
  raw_archive/<doctor>_<batch>/{raw_audio, raw_transcripts, raw_transcripts.csv}

Key safeguards:
  - Strict single-doctor isolation (only keeps files matching --doctor prefix)
  - Deduplicates repeated exports (keeps largest / newest file per stem)
  - Strips optional [XXX/pmt] "Dictated but not proofread" boilerplate footer
  - Silero VAD + faster-whisper tiny.en anchor chunking (<= 28 s, 16 kHz mono PCM_16, <700 MB RAM)
  - Patient-disjoint 80 / 10 / 10 splitting grouped by patient ID (fallback source_file)

Usage:
    python prepare_doctor_dataset.py --source-dir "D:\\Downloads\\alex_NOV\\alex_NOV" --doctor DC-22089 --batch nov_2026
    python prepare_doctor_dataset.py --source-dir "D:\\Downloads\\Jessica 1\\Jessica nov" --doctor DC-22380 --batch nov_2026
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import av
import docx
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from silero_vad import get_speech_timestamps, load_silero_vad

import split_dataset as sd
from postprocess import clean_ws

AUDIO_EXTS = (".m4a", ".wav", ".mp3", ".flac", ".ogg", ".dss")
TARGET_SR = 16000
MIN_RMS_DBFS = -50.0
MIN_SPEECH_RATIO = 0.20
SEVERE_CLIP_RATIO = 0.05


def extract_docx_text(docx_path: str) -> str:
    """Extract paragraph + table text cleanly in reading order via python-docx."""
    doc = docx.Document(docx_path)
    blocks: List[str] = []
    for p in doc.paragraphs:
        t = p.text.strip()
        if t:
            blocks.append(t)
    for tbl in doc.tables:
        for row in tbl.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                blocks.append(" ".join(cells))
    return "\n".join(blocks).strip()


def extract_patient_group(source_file: str) -> str:
    """Extract numeric patient ID from DC-xxxxx_<NAME>_<PATIENT_ID>_... (handles -2/-3 suffixes, apostrophes)."""
    stem = os.path.splitext(os.path.basename(source_file))[0]
    m = re.match(r"^DC-\d+_[A-Za-z0-9'\-]+_(\d+)(?:_|$)", stem)
    if m:
        return f"pid_{m.group(1)}"
    return source_file


def collect_and_pair_sources(
    source_dir: str,
    doctor_id: str,
    raw_arch_dir: Path,
    qc_out_dir: Path,
) -> pd.DataFrame:
    """Recursively collect, deduplicate, and pair exact <doctor_id>_*.m4a <-> .docx files."""
    src_root = Path(source_dir)
    if not src_root.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_root}")

    audio_cands: Dict[str, List[Tuple[int, float, Path]]] = defaultdict(list)
    docx_cands: Dict[str, List[Tuple[int, float, Path]]] = defaultdict(list)
    unmatched_rows: List[dict] = []

    for dp, _, fns in os.walk(src_root):
        for fn in sorted(fns):
            if fn.startswith("~$"):
                continue
            p = Path(dp) / fn
            ext = p.suffix.lower()
            stem = p.stem
            if ext not in AUDIO_EXTS and ext != ".docx":
                continue

            if not stem.startswith(f"{doctor_id}_"):
                unmatched_rows.append({
                    "kind": "audio" if ext in AUDIO_EXTS else "docx",
                    "file_id": stem,
                    "source_path": str(p),
                    "reason": f"non_{doctor_id}_prefix",
                })
                continue

            st = p.stat()
            item = (st.st_size, st.st_mtime, p)
            if ext in AUDIO_EXTS:
                audio_cands[stem].append(item)
            else:
                docx_cands[stem].append(item)

    # Pick largest then newest export when duplicate stems exist across subfolders
    audio_map = {s: max(items, key=lambda x: (x[0], x[1]))[2] for s, items in audio_cands.items()}
    docx_map = {s: max(items, key=lambda x: (x[0], x[1]))[2] for s, items in docx_cands.items()}

    matched_stems = sorted(set(audio_map) & set(docx_map))
    for s in sorted(set(audio_map) - set(docx_map)):
        unmatched_rows.append({"kind": "audio", "file_id": s, "source_path": str(audio_map[s]), "reason": "missing_docx"})
    for s in sorted(set(docx_map) - set(audio_map)):
        unmatched_rows.append({"kind": "docx", "file_id": s, "source_path": str(docx_map[s]), "reason": "missing_audio"})

    if not matched_stems:
        raise RuntimeError(f"No matched {doctor_id} audio+.docx pairs found under {src_root}")

    raw_audio_dir = raw_arch_dir / "raw_audio"
    raw_txt_dir = raw_arch_dir / "raw_transcripts"
    raw_audio_dir.mkdir(parents=True, exist_ok=True)
    raw_txt_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for idx, stem in enumerate(matched_stems, start=1):
        a_src = audio_map[stem]
        d_src = docx_map[stem]
        a_dst = raw_audio_dir / a_src.name
        t_dst = raw_txt_dir / f"{stem}.txt"

        if not a_dst.exists():
            shutil.copy2(a_src, a_dst)

        txt = extract_docx_text(str(d_src))
        t_dst.write_text(txt + "\n", encoding="utf-8", newline="\n")

        dur = 0.0
        try:
            with av.open(str(a_src)) as cont:
                dur = round(float(cont.duration / av.time_base), 2) if cont.duration else 0.0
        except Exception:
            pass

        rows.append({
            "pair_index": idx,
            "file_id": stem,
            "filename": a_src.name,
            "txt_file": f"raw_transcripts/{stem}.txt",
            "duration_sec": dur,
            "has_blank_marker": "___" in txt,
            "transcription": " ".join(txt.split()),
            "source_audio_path": str(a_src),
            "source_docx_path": str(d_src),
        })

    df_raw = pd.DataFrame(rows)
    df_raw.to_csv(raw_arch_dir / "raw_transcripts.csv", index=False, encoding="utf-8")
    pd.DataFrame(unmatched_rows, columns=["kind", "file_id", "source_path", "reason"]).to_csv(
        qc_out_dir / "unmatched_report.csv", index=False, encoding="utf-8"
    )
    print(
        f"[{doctor_id}] Paired {len(df_raw)} recordings ({df_raw['duration_sec'].sum() / 3600:.2f} hrs) | "
        f"unmatched/skipped={len(unmatched_rows)}",
        flush=True,
    )
    return df_raw


def split_and_qc_recordings(
    df_raw: pd.DataFrame,
    doctor_id: str,
    raw_arch_dir: Path,
    qc_out_dir: Path,
) -> pd.DataFrame:
    """Run Silero VAD + tiny.en anchor splitting (<700 MB RAM) and acoustic/text QC."""
    staging_wavs = raw_arch_dir / "_staging_wavs"
    if staging_wavs.exists():
        shutil.rmtree(staging_wavs, ignore_errors=True)
    staging_wavs.mkdir(parents=True, exist_ok=True)

    raw_audio_dir = raw_arch_dir / "raw_audio"
    raw_txt_dir = raw_arch_dir / "raw_transcripts"

    vad_model = load_silero_vad()
    asr_model = WhisperModel(sd.ASR_MODEL_SIZE, device="cpu", compute_type="int8")

    kept_rows: List[dict] = []
    skipped_rows: List[dict] = []
    qc_rows: List[dict] = []
    seen_md5: Dict[str, str] = {}

    def record_clip(clip_stem: str, clip: np.ndarray, text: str, dur: float, source_file: str) -> None:
        cleaned = clean_ws(sd.FOOTER_LINE_RE.sub("", text)).strip()
        if not cleaned or len(cleaned.split()) < 1:
            skipped_rows.append({"filename": clip_stem, "reason": "empty_after_clean"})
            return

        rms = float(np.sqrt(np.mean(clip ** 2))) if len(clip) else 0.0
        rms_dbfs = round(20.0 * np.log10(max(rms, 1e-12)), 2)
        clip_ratio = float(np.mean(np.abs(clip) >= 0.99)) if len(clip) else 0.0
        speech_ts = get_speech_timestamps(torch.from_numpy(clip), vad_model, sampling_rate=TARGET_SR)
        speech_sec = sum((s["end"] - s["start"]) / TARGET_SR for s in speech_ts)
        speech_ratio = round(speech_sec / max(dur, 1e-6), 4)
        wps = round(len(cleaned.split()) / max(dur, 1e-6), 3)

        wav_path = staging_wavs / f"{clip_stem}.wav"
        sf.write(str(wav_path), clip, TARGET_SR, subtype="PCM_16")
        md5 = hashlib.md5(wav_path.read_bytes()).hexdigest()

        rejected = False
        reject_reason = ""
        if dur < sd.MIN_DUR:
            rejected, reject_reason = True, "duration_too_short"
        elif dur > sd.MAX_DIRECT_DUR:
            rejected, reject_reason = True, "duration_too_long"
        elif speech_ratio < MIN_SPEECH_RATIO:
            rejected, reject_reason = True, "low_speech_ratio"
        elif rms_dbfs < MIN_RMS_DBFS:
            rejected, reject_reason = True, "low_rms_dbfs"
        elif clip_ratio > SEVERE_CLIP_RATIO:
            rejected, reject_reason = True, "severe_clipping"
        elif md5 in seen_md5:
            rejected, reject_reason = True, "duplicate_audio"

        flags = []
        if wps < 1.0 or wps > 4.0:
            flags.append("wps_out_of_range")
        if clip_ratio >= 0.01:
            flags.append("moderate_clipping")

        qc_rows.append({
            "stem": clip_stem,
            "doctor": doctor_id,
            "duration": round(dur, 2),
            "speech_ratio": speech_ratio,
            "rms_dbfs": rms_dbfs,
            "clipping_ratio": round(clip_ratio, 6),
            "words_per_sec": wps,
            "rejected": rejected,
            "reject_reason": reject_reason,
            "flags": ";".join(flags),
        })

        if rejected:
            wav_path.unlink(missing_ok=True)
            skipped_rows.append({"filename": clip_stem, "reason": reject_reason})
            return

        seen_md5[md5] = clip_stem
        kept_rows.append({
            "file_name": f"{clip_stem}.wav",
            "transcription": cleaned,
            "duration": round(dur, 2),
            "source_file": source_file,
            "doctor_id": doctor_id,
            "patient_group": extract_patient_group(source_file),
            "staging_wav": str(wav_path),
        })

    for idx, row in df_raw.iterrows():
        filename = str(row["filename"]).strip()
        stem = Path(filename).stem
        audio_path = raw_audio_dir / filename
        txt_path = raw_txt_dir / f"{stem}.txt"

        multiline_txt = txt_path.read_text(encoding="utf-8-sig")
        body_lines, _ = sd.split_footer_lines(multiline_txt)
        words, _, _, has_marker = sd.parse_body_words(body_lines)
        if not words:
            skipped_rows.append({"filename": filename, "reason": "empty_transcription"})
            continue

        try:
            audio = sd.load_audio_16k_mono(str(audio_path))
        except Exception as exc:
            skipped_rows.append({"filename": filename, "reason": f"load_failed: {exc}"})
            continue

        total_dur = len(audio) / TARGET_SR
        if total_dur < sd.MIN_DUR:
            skipped_rows.append({"filename": filename, "reason": "too_short"})
            del audio
            continue

        speech_ts = get_speech_timestamps(torch.from_numpy(audio), vad_model, sampling_rate=TARGET_SR)

        if total_dur <= sd.MAX_DIRECT_DUR:
            text = sd.clean_transcript(" ".join(body_lines), strip_fillers=True)
            reason = sd.check_clip(audio, text, total_dur, speech_ts, 0, len(audio), has_unin=has_marker, drop_unin=True)
            if reason:
                skipped_rows.append({"filename": filename, "reason": reason})
            else:
                record_clip(stem, audio, text, total_dur, filename)
            if (idx + 1) % 10 == 0 or idx < 3 or (idx + 1) == len(df_raw):
                cur_mb, peak_mb = sd.get_rss_mb()
                print(f"[{doctor_id}] [{idx + 1}/{len(df_raw)}] -> total_kept={len(kept_rows)} | RAM={cur_mb} MB (peak {peak_mb} MB)", flush=True)
            del audio
            gc.collect()
            continue

        try:
            aligned_words = sd.align_via_asr(audio, body_lines, asr_model, speech_ts)
        except Exception as exc:
            skipped_rows.append({"filename": filename, "reason": f"alignment_failed: {exc}"})
            del audio
            gc.collect()
            continue

        if not aligned_words:
            skipped_rows.append({"filename": filename, "reason": "no_word_timestamps"})
            del audio
            gc.collect()
            continue

        chunks = sd.make_chunks(aligned_words)
        kept_here = 0
        for c_idx, ch in enumerate(chunks):
            p_start, p_end = sd.clip_bounds(chunks, c_idx, total_dur)
            dur = p_end - p_start
            s_smp, e_smp = int(p_start * TARGET_SR), int(p_end * TARGET_SR)
            clip = audio[s_smp:e_smp]
            text = sd.clean_transcript(" ".join(w["text"] for w in ch), strip_fillers=True)
            chunk_unin = any(w.get("has_unin", False) for w in ch)
            reason = sd.check_clip(clip, text, dur, speech_ts, s_smp, e_smp, has_unin=chunk_unin, drop_unin=True)
            if reason:
                skipped_rows.append({"filename": f"{filename}#seg{c_idx}", "reason": reason})
                continue
            record_clip(f"{stem}_seg_{c_idx:04d}", clip, text, dur, filename)
            kept_here += 1

        if (idx + 1) % 10 == 0 or idx < 3 or (idx + 1) == len(df_raw):
            cur_mb, peak_mb = sd.get_rss_mb()
            print(f"[{doctor_id}] [{idx + 1}/{len(df_raw)}] -> total_kept={len(kept_rows)} | RAM={cur_mb} MB (peak {peak_mb} MB)", flush=True)

        del audio, aligned_words, chunks
        if (idx + 1) % 20 == 0:
            gc.collect()

    del asr_model, vad_model
    gc.collect()

    qc_df = pd.DataFrame(qc_rows)
    qc_df.to_csv(qc_out_dir / "qc_metrics.csv", index=False, encoding="utf-8")
    qc_df[qc_df["rejected"]].to_csv(qc_out_dir / "rejected.csv", index=False, encoding="utf-8")
    qc_df[qc_df["flags"] != ""].to_csv(qc_out_dir / "flagged.csv", index=False, encoding="utf-8")
    pd.DataFrame(skipped_rows, columns=["filename", "reason"]).to_csv(qc_out_dir / "skipped.csv", index=False, encoding="utf-8")

    return pd.DataFrame(kept_rows)


def assign_balanced_patient_splits(
    df: pd.DataFrame,
    n_trials: int = 100,
    pinned_test_groups: set[str] | None = None,
) -> pd.DataFrame:
    """Partition groups (patient_id) into 80/10/10 train/validation/test balanced by duration.

    When pinned_test_groups is provided (e.g. from a prior batch's test/metadata.csv),
    those patient groups are locked into test/ so cross-batch benchmarks remain leak-free
    and apples-to-apples.
    """
    groups = sorted(df["patient_group"].unique())
    if len(groups) < 3:
        raise RuntimeError(f"Need at least 3 patient groups for 3 splits, got {len(groups)}")

    grp_dur = df.groupby("patient_group")["duration"].sum().to_dict()
    total_dur = sum(grp_dur.values())
    n_val = max(1, round(0.10 * len(groups)))
    n_test = max(1, round(0.10 * len(groups)))

    pinned = set(groups) & set(pinned_test_groups or ())
    free_groups = [g for g in groups if g not in pinned]
    extra_test = max(0, n_test - len(pinned))
    if len(free_groups) < extra_test + n_val + 1:
        raise RuntimeError(
            f"Not enough unpinned patient groups ({len(free_groups)}) for extra_test={extra_test} + val={n_val}"
        )

    best_score = float("inf")
    best_assign: Dict[str, str] = {}

    for seed in range(n_trials):
        rng = random.Random(42 + seed)
        shuffled = list(free_groups)
        rng.shuffle(shuffled)
        test_g = pinned | set(shuffled[:extra_test])
        val_g = set(shuffled[extra_test : extra_test + n_val])
        train_g = set(shuffled[extra_test + n_val :])

        d_tr = sum(grp_dur[g] for g in train_g) / total_dur
        d_va = sum(grp_dur[g] for g in val_g) / total_dur
        d_te = sum(grp_dur[g] for g in test_g) / total_dur
        score = abs(d_tr - 0.80) + abs(d_va - 0.10) + abs(d_te - 0.10) + abs(d_va - d_te)
        if score < best_score:
            best_score = score
            best_assign = {g: ("test" if g in test_g else ("validation" if g in val_g else "train")) for g in groups}

    out = df.copy()
    out["split"] = out["patient_group"].map(best_assign)
    return out


def export_audiofolder(df: pd.DataFrame, doctor_id: str, batch_id: str, raw_arch_dir: Path, qc_out_dir: Path) -> None:
    """Move WAVs into dataset/<doctor>/<batch>/{train,validation,test}/ + metadata.csv."""
    ds_root = Path("dataset") / doctor_id / batch_id
    if ds_root.exists():
        shutil.rmtree(ds_root)

    manifest_rows = []
    for split in ("train", "validation", "test"):
        sp_dir = ds_root / split
        sp_dir.mkdir(parents=True, exist_ok=True)
        sub = df[df["split"] == split].reset_index(drop=True)

        meta_rows = []
        for _, r in sub.iterrows():
            src_wav = Path(r["staging_wav"])
            dst_wav = sp_dir / r["file_name"]
            shutil.move(str(src_wav), str(dst_wav))
            meta_rows.append({
                "file_name": r["file_name"],
                "transcription": r["transcription"],
                "duration": r["duration"],
                "source_file": r["source_file"],
                "doctor_id": doctor_id,
            })
            manifest_rows.append({
                "split": split,
                "audio_file": f"{split}/{r['file_name']}",
                "transcription": r["transcription"],
                "duration": r["duration"],
                "source_file": r["source_file"],
                "doctor_id": doctor_id,
            })

        pd.DataFrame(meta_rows).to_csv(sp_dir / "metadata.csv", index=False, encoding="utf-8")
        mins = sub["duration"].sum() / 60.0
        print(
            f"  [{split:10s}] clips={len(sub):4d} | patients={sub['patient_group'].nunique():3d} | "
            f"sources={sub['source_file'].nunique():3d} | {mins:.2f} min ({mins / 60:.2f} hrs)",
            flush=True,
        )

    pd.DataFrame(manifest_rows).to_csv(qc_out_dir / "dataset_manifest.csv", index=False, encoding="utf-8")
    shutil.rmtree(raw_arch_dir / "_staging_wavs", ignore_errors=True)

    # Create Strategy B model directory placeholders matching DC-22248
    for sub in ("adapters", "merged"):
        (Path("models") / sub / doctor_id).mkdir(parents=True, exist_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare a new doctor dataset into S3-ready AudioFolder splits.")
    ap.add_argument("--source-dir", required=True, help="Input directory containing .m4a and .docx files")
    ap.add_argument("--doctor", required=True, help="Doctor ID prefix (e.g. DC-22089, DC-22380)")
    ap.add_argument("--batch", default="nov_2026", help="Batch folder name (default: nov_2026)")
    args = ap.parse_args()

    raw_arch_dir = Path("raw_archive") / f"{args.doctor}_{args.batch}"
    qc_out_dir = Path("outputs") / "qc" / args.doctor / args.batch
    raw_arch_dir.mkdir(parents=True, exist_ok=True)
    qc_out_dir.mkdir(parents=True, exist_ok=True)

    df_raw = collect_and_pair_sources(args.source_dir, args.doctor, raw_arch_dir, qc_out_dir)
    df_clips = split_and_qc_recordings(df_raw, args.doctor, raw_arch_dir, qc_out_dir)
    if df_clips.empty:
        raise RuntimeError(f"No valid clips produced for {args.doctor}")

    df_split = assign_balanced_patient_splits(df_clips)
    export_audiofolder(df_split, args.doctor, args.batch, raw_arch_dir, qc_out_dir)
    print(f"Done preparing {args.doctor}/{args.batch}!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
