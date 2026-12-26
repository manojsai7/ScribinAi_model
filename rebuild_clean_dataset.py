"""
rebuild_clean_dataset.py: Production sentence-level dataset builder & cleaner.

Fixes the two root data flaws discovered in DC-22089 (Alex) & DC-22380 (Jessica):
  1. Never force-interpolates unspoken EHR headers (Patient Name, Record #, DOB, DOI) onto
     opening audio when the doctor didn't dictate them (prevents random-name hallucinations).
  2. Strips unspoken EHR boilerplate & pasted prior-note macros at SENTENCE / SUBSECTION
     granularity instead of dropping entire 250-word paragraphs (recovering spoken Physical Exam
     & HPI dictation while never cutting chunks mid-sentence).

Supports merging multiple raw batches for one doctor (e.g. Alex nov_2026 + Alex_2nd_dataset_oct),
normalizes smart quotes to clean ASCII, deduplicates audio via MD5, enforces US-English labels,
and produces patient-ID-disjoint 80/10/10 AudioFolder splits.

Usage:
    # Local CPU test on 10 recordings
    python rebuild_clean_dataset.py --doctor DC-22089 --batch clean_v2 --limit 10 \\
        --sources raw_archive/DC-22089_nov_2026 "D:\\Downloads\\Alex_2nd_dataset_oct\\Alex_2nd_dataset_oct"

    # Full GPU rebuild on EC2 L4/A10G
    python rebuild_clean_dataset.py --doctor DC-22089 --batch clean_v2 --device cuda \\
        --asr-model large-v3-turbo \\
        --sources raw_archive/DC-22089_nov_2026 "D:\\Downloads\\Alex_2nd_dataset_oct\\Alex_2nd_dataset_oct"
"""
from __future__ import annotations

import argparse
import ctypes
import difflib
import gc
import hashlib
import json
import os
import random
import re
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import docx
import jiwer
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from silero_vad import get_speech_timestamps, load_silero_vad

import prepare_doctor_dataset as pdd
import split_dataset as sd
from eval_metrics import normalize_lexical
from infer import decode_audio_16k
from pipeline.english_guard import build_us_english_suppress_tokens, has_foreign_script
from postprocess import clean_ws

TARGET_SR = 16000
MAX_CHUNK_SEC = 25.0
MAX_DIRECT_SEC = 28.0
MAX_GAP_MERGE_SEC = 2.5
MIN_DUR = 1.0
MIN_SPEECH_RATIO = 0.35
MIN_RMS_DBFS = -50.0
MIN_CPS, MAX_CPS = 1.5, 35.0
MAX_CLIP_RATIO = 0.05
DEFAULT_MIN_SNR_DB = 8.0
CHUNK_WER_FLAG_THRESHOLD = 0.45
CHUNK_WER_HARD_DROP_THRESHOLD = 0.85
MAX_SAFETY_CLIPS_DEFAULT = 40

_NKDA_CLIP_RE = re.compile(r"^allergies\s*:\s*(?:the patient has )?(?:no known (?:drug )?allergies|nkda)\.?$", re.I)
_ALG_START_RE = re.compile(r"^allergies\s*:", re.I)
_HDR_STRAT_RE = re.compile(r"(patient name\s*:|record\s*#\s*:|date of birth\s*:|date of injury\s*:)", re.I)
_SAFETY_PHRASE_RE = re.compile(
    r"^(?:allergies\s*:.*(?:no known|nkda|denies|none)|the patient denies\b|denies any\b|no known drug allergies\b)",
    re.I,
)
_KEEP_UPPER_ACRONYMS = {
    "MRI", "CT", "EMG", "NCV", "ACDF", "NKDA", "HEENT", "PERRLA", "EOMI",
    "MVA", "PMH", "PSH", "ROS", "HPI", "DOB", "DOI", "PRN", "BID", "TID", "QID",
    "IV", "IM", "PO", "NSAID", "NSAIDS", "PT", "OT", "BP", "HR", "SLR", "FABER",
}


def _is_clinical_safety_phrase(text: str) -> bool:
    """Return True for short clinically critical negation/allergy lines exempt from tight boilerplate capping."""
    t = clean_ws(text or "")
    return bool(t and len(t.split()) <= 16 and _SAFETY_PHRASE_RE.search(t))


def _is_all_caps_label(text: str) -> bool:
    alpha = [c for c in (text or "") if c.isalpha()]
    return len(alpha) >= 10 and (text or "") == (text or "").upper()


def _normalize_all_caps_text(text: str) -> str:
    """Convert pure ALL-CAPS transcripts to readable sentence case while preserving clinical acronyms & spine levels."""
    if not _is_all_caps_label(text):
        return text
    out_words: List[str] = []
    cap_next = True
    for raw_w in text.split():
        core = raw_w.strip(".,;:!?()[]{}\"'")
        core_u = core.upper()
        if core_u in _KEEP_UPPER_ACRONYMS or re.fullmatch(r"[CTLS]\d+(?:-[CTLS]?\d+)*", core_u):
            w_out = raw_w
        else:
            wl = raw_w.lower()
            if cap_next:
                w_out = wl[0].upper() + wl[1:] if wl else wl
            else:
                w_out = wl
        out_words.append(w_out)
        cap_next = raw_w.endswith((".", "!", "?", ":"))
    return " ".join(out_words)


def _score_chunk_wer(ref_text: str, asr_words: List[str]) -> Tuple[Optional[float], float]:
    """Compute lexical chunk WER and word-length ratio between reference label and alignment ASR window."""
    norm_ref = normalize_lexical(ref_text)
    norm_asr = normalize_lexical(" ".join(asr_words))
    rw = len(norm_ref.split())
    aw = len(norm_asr.split())
    ratio = round(aw / rw, 3) if rw > 0 else 0.0
    if rw == 0:
        return None, ratio
    wer_val = float(jiwer.wer(norm_ref, norm_asr)) if aw > 0 else 1.0
    return round(wer_val, 4), ratio


def stratify_patient_splits(df_clips: pd.DataFrame, *, seed: int = 42) -> pd.DataFrame:
    """Assign patient-ID-disjoint 80/10/10 splits stratified across nkda, alg_other, hdr, and body strata."""
    rng = random.Random(seed)
    pid_groups: Dict[str, List[int]] = defaultdict(list)
    for idx, row in df_clips.iterrows():
        pid_groups[str(row["patient_group"])].append(int(idx))

    strata: Dict[str, List[str]] = defaultdict(list)
    for pg, idxs in sorted(pid_groups.items()):
        texts = [str(df_clips.at[i, "transcription"]).strip() for i in idxs]
        if any(_NKDA_CLIP_RE.search(t) for t in texts):
            strata["nkda"].append(pg)
        elif any(_ALG_START_RE.search(t) for t in texts):
            strata["alg_other"].append(pg)
        elif any(_HDR_STRAT_RE.search(t) for t in texts):
            strata["hdr"].append(pg)
        else:
            strata["body"].append(pg)

    split_map: Dict[int, str] = {}
    for st_name in ("nkda", "alg_other", "hdr", "body"):
        grp = list(strata[st_name])
        rng.shuffle(grp)
        n = len(grp)
        if n >= 10:
            n_val = max(1, round(n * 0.10))
            n_test = max(1, round(n * 0.10))
        elif n >= 3:
            n_val = 1
            n_test = 1
        else:
            n_val = 0
            n_test = 0
        for pg in grp[:n_val]:
            for i in pid_groups[pg]:
                split_map[i] = "validation"
        for pg in grp[n_val : n_val + n_test]:
            for i in pid_groups[pg]:
                split_map[i] = "test"
        for pg in grp[n_val + n_test :]:
            for i in pid_groups[pg]:
                split_map[i] = "train"

    out = df_clips.copy()
    out["split"] = [split_map[int(i)] for i in out.index]
    return out
DEFAULT_WARN_SNR_DB = 14.0
MIN_NON_SPEECH_SEC_FOR_SNR = 0.30

_HEADER_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        "title",
        re.compile(
            r"^(?:"
            r"FOLLOW[\s-]*UP(?:\s+TELE(?:PHONE|HEALTH))?\s+NOTE|"
            r"(?:TELEHEALTH\s+)?NEW\s+PATIENT\s+EVALUATION|"
            r"PATIENT\s+EVALUATION(?:\s+\d+)?|"
            r"POSTOPERATIVE(?:\s+TELE(?:PHONE|HEALTH))?\s+NOTE|"
            r"TELEPHONE\s+CONVERSATION(?:\s+NOTE)?|"
            r"SURGICAL\s+COST\s+LETTER|"
            r"CAUSATION\s+LETTER|"
            r"MEDICAL\s+RECORD\s+REVIEW|"
            r"RADIOLOGIC(?:AL)?\s+INTERPRETATION|"
            r"LETTER|NOTE"
            r")$",
            re.I,
        ),
    ),
    ("salutation", re.compile(r"^(?:Dear\s+(?:Mr|Ms|Mrs|Dr)\.?\s+[^:]+[:.,]?|Re\s*:\s*(.*))$", re.I)),
    ("patient_name", re.compile(r"^Patient\s+Name\s*:\s*(.*)$", re.I)),
    ("record_number", re.compile(r"^Record\s*#?\s*:\s*(.*)$", re.I)),
    ("visit_date", re.compile(r"^Date\s*:\s*(.*)$", re.I)),
    ("dob", re.compile(r"^Date\s+of\s+Birth\s*:\s*(.*)$", re.I)),
    ("doi", re.compile(r"^Date\s+of\s+Injury\s*:\s*(.*)$", re.I)),
]

# Unconditional non-spoken editor/transcriber markers and signature/closing blocks
_UNCONDITIONAL_META_RE = re.compile(
    r"^(?:"
    r"DICTATION\s+ENDS\s+ABRUPTLY\.?|"
    r"Dear\s+(?:Mr|Ms|Mrs|Dr)\.?|"
    r"Re\s*:\s*$|"
    r"\d{1,2}/\d{1,2}/\d{2,4}|"
    r"[.\-_=*\s]+"
    r")$",
    re.I,
)

_SIGNATURE_RE = re.compile(
    r"^(?:Thomas\s+F\.\s+Roush|Jason\s+M\.\s+Highsmith|Spine\s+Surgeon|Board\s+Certified|"
    r"Sincerely(?:\s+yours)?|Electronically\s+signed|cc\s*:|[A-Z]{2,5}/pmt|Dictated\s+but\s+not)",
    re.I,
)

# Inline EHR subsection cues inside long History / ROS / Physical Exam / Plan paragraphs
_SUBSECTION_SPLIT_RE = re.compile(
    r"(?=(?<!\w)(?:"
    r"Subjective|History\s+of\s+Present\s+Illness|Chief\s+Complaint|"
    r"Past\s+Medical\s+History|Past\s+Surgical\s+History|Social\s+History|Family\s+History|"
    r"Medications|Allergies|Review\s+of\s+Systems|"
    r"Constitutional|Head|Eyes|Ears?,?\s*Nose,?(?:\s*Mouth,)?\s*(?:and\s+)?Throat|Mouth|Throat|"
    r"Cardiovascular|Respiratory|Gastrointestinal|Genitourinary|Skin|Endocrine|"
    r"Hematologic/?Lymphatic|Allergic/?Immunologic|Psychiatric|"
    r"Physical\s+Examination|Neurological\s+Examination|"
    r"General|Vital\s+Signs|HEENT|Neck|Chest|Heart|Abdomen|Neurological|"
    r"Musculoskeletal|Extremities|Cervical\s+spine|Lumbar\s+spine|Thoracic\s+spine|"
    r"Radiology\s+Data|Diagnostic\s+Impression|Diagnostic\s+Assessment|Treatment/?Plan"
    r")\s*:)",
    re.IGNORECASE,
)

_STANDALONE_HEADING_RE = re.compile(r"^[A-Za-z][A-Za-z0-9\s/&,()-]{1,42}:$")
_STOPWORDS = {
    "the", "and", "of", "or", "is", "are", "was", "were", "to", "in", "on", "a", "an",
    "for", "with", "at", "by", "as", "be", "this", "that", "from", "no", "not", "it",
    "its", "his", "her", "their", "patient", "denies", "states", "reports",
}

_MONTH_NAMES = {
    1: "january", 2: "february", 3: "march", 4: "april", 5: "may", 6: "june",
    7: "july", 8: "august", 9: "september", 10: "october", 11: "november", 12: "december",
}
_DATE_SLASH_RE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{2,4})$")


def _preload_cublas_if_needed() -> None:
    import importlib.util
    import sys

    cand_dirs: List[Path] = []
    spec = importlib.util.find_spec("nvidia.cublas")
    if spec and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            cand_dirs.append(Path(loc) / "lib")
    for p in sys.path:
        if p:
            cand_dirs.append(Path(p) / "nvidia" / "cublas" / "lib")

    loaded = False
    for d in cand_dirs:
        if d.is_dir():
            for lib in ("libcublas.so.12", "libcublasLt.so.12"):
                lib_path = d / lib
                if lib_path.is_file():
                    ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
                    loaded = True
            if loaded:
                return


def _is_zip_docx(path: Path) -> bool:
    """Return True if path is a valid .docx ZIP container (even with no file extension, e.g. Alex MRR)."""
    try:
        with path.open("rb") as fh:
            if fh.read(4) != b"PK\x03\x04":
                return False
        with zipfile.ZipFile(path) as zf:
            return "word/document.xml" in zf.namelist()
    except Exception:
        return False


def _read_text_from_source(path: Path) -> str:
    if path.suffix.lower() == ".docx" or (path.suffix == "" and _is_zip_docx(path)):
        return pdd.extract_docx_text(str(path))
    return path.read_text(encoding="utf-8-sig", errors="ignore")


def _extract_iso_dates(stem: str) -> set[str]:
    mmdd = re.findall(r"(\d{2})-(\d{2})-(\d{4})", stem)
    ymd = re.findall(r"(\d{4})-(\d{2})-(\d{2})", stem)
    return {f"{y}-{m}-{d}" for m, d, y in mmdd} | {f"{y}-{m}-{d}" for y, m, d in ymd}


def _extract_pid_any(stem: str) -> str:
    g = pdd.extract_patient_group(stem)
    if g.startswith("pid_"):
        return g[4:]
    m = re.match(r"^(\d{5,8})(?:_|$)", stem)
    return m.group(1) if m else ""


def _strip_urgent_token(stem: str) -> str:
    return re.sub(r"_?URGENT$", "", stem.strip(), flags=re.I).rstrip("_")


def collect_sources(
    source_dirs: List[str],
    doctor_id: str,
    qc_out_dir: Path,
    *,
    recover_pid_date_matches: bool = False,
    allow_unprefixed: bool = False,
) -> pd.DataFrame:
    """Collect, deduplicate, and pair audio (.m4a/.wav) <-> text (.docx/.txt/extensionless docx) across folders."""
    audio_map: Dict[str, Tuple[int, float, Path, int]] = {}
    text_map: Dict[str, Tuple[int, float, Path, int]] = {}
    alt_text_map: Dict[str, Tuple[int, float, Path, int]] = {}  # non-prefixed docs inside same folder (e.g. <PID>_<NAME>_<YYYY-MM-DD>_*.docx)

    for dir_idx, sdir in enumerate(source_dirs):
        root = Path(sdir)
        if not root.is_dir():
            raise FileNotFoundError(f"Source folder not found: {root}")
        for dp, _, fns in os.walk(root):
            for fn in sorted(fns):
                if fn.startswith("~$"):
                    continue
                p = Path(dp) / fn
                ext = p.suffix.lower()
                stem = p.stem
                st = p.stat()
                rec = (st.st_size, st.st_mtime, p, dir_idx)

                is_audio = ext in sd.AUDIO_EXTS
                is_text = (ext in (".docx", ".txt")) or (ext == "" and _is_zip_docx(p))
                if not is_audio and not is_text:
                    continue

                if stem.startswith(f"{doctor_id}_") or allow_unprefixed:
                    if is_audio:
                        if stem not in audio_map or rec[:2] > audio_map[stem][:2]:
                            audio_map[stem] = rec
                    else:
                        prev = text_map.get(stem)
                        cur_is_docx = ext == ".docx" or ext == ""
                        prev_is_docx = bool(prev and (prev[2].suffix.lower() == ".docx" or prev[2].suffix == ""))
                        if prev is None or (cur_is_docx and not prev_is_docx) or rec[:2] > prev[:2]:
                            text_map[stem] = rec
                elif recover_pid_date_matches and is_text and _extract_pid_any(stem):
                    if stem not in alt_text_map or rec[:2] > alt_text_map[stem][:2]:
                        alt_text_map[stem] = rec

    matched_pairs: List[Tuple[str, Tuple[int, float, Path, int], Tuple[int, float, Path, int], str]] = []
    used_audio: set[str] = set()
    used_text: set[str] = set()
    used_alt_text: set[str] = set()

    # Pass 1: exact filename stem match
    for stem in sorted(set(audio_map) & set(text_map)):
        matched_pairs.append((stem, audio_map[stem], text_map[stem], "exact_stem"))
        used_audio.add(stem)
        used_text.add(stem)

    if recover_pid_date_matches:
        # Pass 2: trailing URGENT suffix normalization within the same source folder
        rem_t_norm: Dict[str, List[str]] = defaultdict(list)
        for ts in sorted(set(text_map) - used_text):
            rem_t_norm[(text_map[ts][3], _strip_urgent_token(ts))].append(ts)
        for ast in sorted(set(audio_map) - used_audio):
            key = (audio_map[ast][3], _strip_urgent_token(ast))
            cands = rem_t_norm.get(key, [])
            if len(cands) == 1 and cands[0] not in used_text:
                ts = cands[0]
                matched_pairs.append((ast, audio_map[ast], text_map[ts], "urgent_suffix_norm"))
                used_audio.add(ast)
                used_text.add(ts)

        # Pass 3: strict 1-to-1 (source_dir, patient_id, iso_date) match for short-named docs (<PID>_<NAME>_<YYYY-MM-DD>_*.docx)
        rem_a = sorted(set(audio_map) - used_audio)
        rem_alt = sorted(set(alt_text_map) - used_alt_text)
        pair_a_to_docs: Dict[str, List[str]] = defaultdict(list)
        pair_d_to_auds: Dict[str, List[str]] = defaultdict(list)
        for ast in rem_a:
            apid = _extract_pid_any(ast)
            adates = _extract_iso_dates(ast)
            adir = audio_map[ast][3]
            if not apid or not adates:
                continue
            for dst in rem_alt:
                drec = alt_text_map[dst]
                if drec[3] != adir or _extract_pid_any(dst) != apid:
                    continue
                if adates & _extract_iso_dates(dst):
                    pair_a_to_docs[ast].append(dst)
                    pair_d_to_auds[dst].append(ast)
        for ast in rem_a:
            dcands = pair_a_to_docs.get(ast, [])
            if len(dcands) == 1:
                dst = dcands[0]
                if len(pair_d_to_auds.get(dst, [])) == 1 and dst not in used_alt_text:
                    matched_pairs.append((ast, audio_map[ast], alt_text_map[dst], "unique_pid_date"))
                    used_audio.add(ast)
                    used_alt_text.add(dst)

    unmatched_rows: List[dict] = []
    for s in sorted(set(audio_map) - used_audio):
        pid = _extract_pid_any(s)
        near = [d for d in text_map if pid and f"_{pid}_" in d] if pid else []
        unmatched_rows.append({
            "kind": "audio_only",
            "file_id": s,
            "path": str(audio_map[s][2]),
            "same_pid_candidates": ";".join(near[:3]),
        })
    for s in sorted(set(text_map) - used_text):
        unmatched_rows.append({"kind": "doc_only", "file_id": s, "path": str(text_map[s][2]), "same_pid_candidates": ""})
    for s in sorted(set(alt_text_map) - used_alt_text):
        unmatched_rows.append({"kind": "alt_doc_unmatched", "file_id": s, "path": str(alt_text_map[s][2]), "same_pid_candidates": ""})

    qc_out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(unmatched_rows, columns=["kind", "file_id", "path", "same_pid_candidates"]).to_csv(
        qc_out_dir / "unmatched_report.csv", index=False, encoding="utf-8"
    )
    rule_counts = Counter(r[3] for r in matched_pairs)
    print(
        f"[{doctor_id}] Paired {len(matched_pairs)} recordings across {len(source_dirs)} folder(s) "
        f"(rules={dict(rule_counts)}) | unmatched={len(unmatched_rows)}",
        flush=True,
    )

    return pd.DataFrame([
        {
            "file_id": stem,
            "filename": arec[2].name,
            "audio_path": str(arec[2]),
            "text_path": str(trec[2]),
            "match_rule": rule,
            "source_dir_idx": arec[3],
        }
        for stem, arec, trec, rule in sorted(matched_pairs, key=lambda x: x[0])
    ])


def compute_clip_noise_stats(
    clip: np.ndarray,
    speech_ts: List[dict],
    s_smp: int,
    e_smp: int,
    sr: int = TARGET_SR,
) -> Dict[str, Optional[float]]:
    """Compute true VAD-separated speech dBFS, non-speech noise floor dBFS, SNR, and clipping ratio."""
    n = len(clip)
    if n == 0:
        return {"rms_dbfs": -99.0, "speech_dbfs": None, "noise_dbfs": None, "snr_db": None, "clip_ratio": 0.0, "non_speech_sec": 0.0}
    rms = float(np.sqrt(np.mean(clip ** 2)))
    rms_dbfs = round(float(20.0 * np.log10(max(rms, 1e-12))), 2)
    clip_ratio = round(float(np.mean(np.abs(clip) >= 0.99)), 6)

    sp_mask = np.zeros(n, dtype=bool)
    for seg in speech_ts:
        ls = max(0, int(seg["start"]) - s_smp)
        le = min(n, int(seg["end"]) - s_smp)
        if le > ls:
            sp_mask[ls:le] = True

    sp = clip[sp_mask]
    ns = clip[~sp_mask]
    ns_sec = len(ns) / float(sr)
    sp_db = round(float(20.0 * np.log10(max(float(np.sqrt(np.mean(sp ** 2))), 1e-12))), 2) if len(sp) else None
    ns_db = round(float(20.0 * np.log10(max(float(np.sqrt(np.mean(ns ** 2))), 1e-12))), 2) if len(ns) else None
    snr_db = round(sp_db - ns_db, 2) if (sp_db is not None and ns_db is not None and ns_sec >= MIN_NON_SPEECH_SEC_FOR_SNR) else None
    return {
        "rms_dbfs": rms_dbfs,
        "speech_dbfs": sp_db,
        "noise_dbfs": ns_db,
        "snr_db": snr_db,
        "clip_ratio": clip_ratio,
        "non_speech_sec": round(ns_sec, 2),
    }


def _norm_token_for_align(tok: str, asr_set: Optional[set[str]] = None) -> List[str]:
    clean = re.sub(r"[^\w./:-]", "", tok)
    m = _DATE_SLASH_RE.match(clean)
    if m and asr_set is not None:
        mo, da, yr = int(m.group(1)), int(m.group(2)), m.group(3)
        yr_full = f"20{yr}" if len(yr) == 2 else yr
        yr_short = str(int(yr) % 100)
        yr_out = yr_short if (yr_short in asr_set and yr_full not in asr_set) else yr_full
        mname = _MONTH_NAMES.get(mo, "")
        cands = [x for x in (mname, str(da), yr_full, yr_short, str(mo)) if x and x in asr_set]
        if cands:
            return [mname or str(mo), str(da), yr_out]
    if clean.isdigit() and asr_set is not None and clean in asr_set:
        return [clean]
    exp = sd.expand_token_for_align(tok).split()
    return exp or [re.sub(r"\W+", "", tok.lower()) or "x"]


def split_clinical_sentences(raw_text: str) -> List[Dict[str, object]]:
    """Split raw note into sentence/header units so boilerplate never poisons spoken exam sentences."""
    units: List[Dict[str, object]] = []
    raw_lines = [clean_ws(ln) for ln in raw_text.splitlines() if ln.strip()]

    for li, ln in enumerate(raw_lines):
        if _SIGNATURE_RE.match(ln) or _UNCONDITIONAL_META_RE.match(ln):
            continue
        if sd.FOOTER_LINE_RE.match(ln):
            continue

        # Check structured opening header lines
        hdr_kind: Optional[str] = None
        hdr_val = ln
        if li <= 12:
            for hk, rx in _HEADER_PATTERNS:
                m = rx.match(ln)
                if m:
                    hdr_kind = hk
                    hdr_val = (m.group(1) or "").strip() if m.groups() else ln
                    break
        if hdr_kind is not None:
            # Drop blank stub fields like "Date:" or "Date of Birth:" with empty value
            if hdr_kind not in ("title", "salutation") and not hdr_val:
                continue
            units.append({"text": ln, "kind": f"header_{hdr_kind}", "val": hdr_val or ln})
            continue
        if li <= 1 and ":" not in ln and re.fullmatch(r"[A-Z][a-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+){1,3}", ln):
            units.append({"text": ln, "kind": "header_patient_name", "val": ln})
            continue

        # Split long paragraphs (like Physical Examination or HPI) at subsection labels then sentences
        sub_blocks = [b.strip() for b in _SUBSECTION_SPLIT_RE.split(ln) if b.strip()]
        for blk in sub_blocks:
            # Keep abbreviations (M.D., D.O., Dr., Ms., Mr., p.r.n.) intact while splitting sentences
            sents = re.split(
                r"(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bMrs\.)(?<!\bD\.O\.)(?<!\bM\.D\.)(?<!\bp\.r\.n\.)(?<=[.!?])\s+(?=[A-Z0-9])",
                blk,
            )
            for s in sents:
                s_clean = sd.clean_transcript(s, strip_fillers=True)
                if not s_clean or _SIGNATURE_RE.match(s_clean) or _UNCONDITIONAL_META_RE.match(s_clean):
                    continue
                if sd.UNIN_TAG_RE.search(s) or sd.BLANK_MARKER_RE.search(s):
                    continue
                if has_foreign_script(s_clean):
                    continue
                units.append({"text": s_clean, "kind": "body", "val": s_clean})
    return units


def _fuzzy_token_score(doc_w: str, asr_w: str) -> float:
    if doc_w == asr_w:
        return 1.0
    if len(doc_w) < 4 or len(asr_w) < 4:
        return 0.0
    ratio = difflib.SequenceMatcher(None, doc_w, asr_w).ratio()
    min_ratio = 0.70 if min(len(doc_w), len(asr_w)) >= 6 else 0.78
    if ratio >= min_ratio:
        return 0.8
    return 0.0


def _cluster_temporal_hits(
    hits: List[int],
    matched_doc: Dict[int, Tuple[float, float]],
    doc_flat: List[str],
    max_gap_sec: float = 3.2,
) -> List[int]:
    """Prune stray SequenceMatcher matches far outside the main contiguous sentence timeline."""
    if len(hits) <= 1:
        return hits
    clusters: List[List[int]] = [[hits[0]]]
    for k in hits[1:]:
        prev_t = matched_doc[clusters[-1][-1]][1]
        cur_t = matched_doc[k][0]
        if abs(cur_t - prev_t) <= max_gap_sec:
            clusters[-1].append(k)
        else:
            clusters.append([k])

    def _cluster_score(cl: List[int]) -> Tuple[int, int]:
        content_hits = sum(1 for k in cl if doc_flat[k] not in _STOPWORDS)
        return (content_hits, len(cl))

    return max(clusters, key=_cluster_score)


def align_spoken_sentences(
    audio: np.ndarray,
    units: List[Dict[str, object]],
    asr_model: WhisperModel,
    vad_model,
    total_dur: float,
    suppress_tokens: Optional[List[int]] = None,
) -> Tuple[List[dict], List[Tuple[str, float, float]], List[dict]]:
    """Align spoken sentence units onto ASR word timestamps; strictly drop unspoken headers & macros."""
    t_kw: Dict[str, object] = {
        "language": "en",
        "task": "transcribe",
        "word_timestamps": True,
        "vad_filter": True,
        "beam_size": 1,
        "temperature": 0.0,
        "condition_on_previous_text": False,
    }
    if suppress_tokens:
        t_kw["suppress_tokens"] = suppress_tokens
    def _collect_asr_words(vad_on: bool) -> List[Tuple[str, float, float]]:
        kw = dict(t_kw)
        kw["vad_filter"] = vad_on
        segs, _ = asr_model.transcribe(audio, **kw)
        words_out: List[Tuple[str, float, float]] = []
        for s in segs:
            for w in (s.words or []):
                tok = re.sub(r"[^a-z0-9]", "", w.word.lower())
                if tok:
                    words_out.append((tok, float(w.start), float(w.end)))
        return words_out

    try:
        asr_words = _collect_asr_words(True)
    except IndexError:
        # faster-whisper find_alignment can raise IndexError on zero-length VAD chunks; retry without vad_filter
        asr_words = _collect_asr_words(False)
    if not asr_words or not units:
        return [], asr_words, []

    asr_flat = [x[0] for x in asr_words]
    asr_set = set(asr_flat)
    opening_flat = asr_flat[:50]
    opening_set = set(opening_flat)

    # Flatten units for sequence matching
    unit_spans: List[Tuple[int, Dict[str, object], int, int]] = []
    doc_flat: List[str] = []
    for ui, u in enumerate(units):
        s_idx = len(doc_flat)
        for tok in str(u["text"]).split():
            doc_flat.extend(_norm_token_for_align(tok, asr_set=asr_set))
        unit_spans.append((ui, u, s_idx, len(doc_flat)))

    sm = difflib.SequenceMatcher(None, doc_flat, asr_flat, autojunk=False)
    matched_doc: Dict[int, Tuple[float, float]] = {}
    for i, j, n in sm.get_matching_blocks():
        for k in range(n):
            matched_doc[i + k] = (asr_words[j + k][1], asr_words[j + k][2])

    # Precompute strong monotonic anchor times per unit for local fuzzy alignment brackets
    anchor_times: List[Optional[Tuple[float, float]]] = [None] * len(unit_spans)
    for pos, (ui, u, s_idx, e_idx) in enumerate(unit_spans):
        if str(u["kind"]).startswith("header_") or _STANDALONE_HEADING_RE.match(str(u["text"])):
            continue
        raw_hits = [k for k in range(s_idx, e_idx) if k in matched_doc]
        cl = _cluster_temporal_hits(raw_hits, matched_doc, doc_flat)
        if len(cl) >= 2:
            anchor_times[pos] = (min(matched_doc[k][0] for k in cl), max(matched_doc[k][1] for k in cl))

    kept_units: List[dict] = []
    prev_dropped = False

    for pos, (ui, u, s_idx, e_idx) in enumerate(unit_spans):
        kind = str(u["kind"])
        unit_text = str(u["text"])
        n_tok = max(e_idx - s_idx, 1)
        raw_hits = [k for k in range(s_idx, e_idx) if k in matched_doc]
        hits = _cluster_temporal_hits(raw_hits, matched_doc, doc_flat)
        frac = len(hits) / n_tok

        if kind.startswith("header_"):
            # CRITICAL: Only keep opening header field if its VALUE tokens actually occur in opening speech!
            val_toks = [t for tok in str(u["val"]).split() for t in _norm_token_for_align(tok, asr_set=opening_set)]
            val_hits = sum(1 for vt in val_toks if vt in opening_set)
            if kind == "header_title":
                keep = val_hits >= max(2, len(val_toks) - 1) if len(val_toks) >= 2 else val_hits == 1
            elif kind in ("header_patient_name", "header_record_number", "header_salutation"):
                keep = val_hits >= max(1, len(val_toks) // 2) and len(hits) >= 1
            elif kind in ("header_visit_date", "header_dob", "header_doi"):
                keep = val_hits >= max(2, len(val_toks) - 1) and len(hits) >= 1
            else:
                keep = frac >= 0.50
            eff_hits_map: Dict[int, Tuple[float, float, float]] = {
                k: (matched_doc[k][0], matched_doc[k][1], 1.0) for k in hits
            }
        elif _STANDALONE_HEADING_RE.match(unit_text):
            # Standalone EHR section heading (e.g. "Review of Systems:", "Physical Examination:"):
            # require 100% of non-stopword heading words tightly clustered in speech.
            content_idx = [k for k in range(s_idx, e_idx) if doc_flat[k] not in _STOPWORDS and len(doc_flat[k]) >= 2]
            if not content_idx:
                keep = False
            else:
                content_hits = [k for k in hits if k in set(content_idx)]
                span_sec = (max(matched_doc[k][1] for k in hits) - min(matched_doc[k][0] for k in hits)) if hits else 999.0
                keep = (len(content_hits) == len(content_idx)) and (span_sec <= len(content_idx) * 1.5 + 1.5)
            eff_hits_map = {k: (matched_doc[k][0], matched_doc[k][1], 1.0) for k in hits}
        else:
            # Determine chronological ASR search window from surrounding anchors or this unit's hits
            prev_end = max((anchor_times[p][1] for p in range(pos - 1, -1, -1) if anchor_times[p] is not None), default=0.0)
            next_start = min((anchor_times[p][0] for p in range(pos + 1, len(unit_spans)) if anchor_times[p] is not None), default=total_dur)
            if hits:
                h_lo = min(matched_doc[k][0] for k in hits) - 3.5
                h_hi = max(matched_doc[k][1] for k in hits) + 3.5
                win_lo = max(0.0, min(prev_end, h_lo) if prev_end <= h_hi else h_lo)
                win_hi = min(total_dur, max(next_start, h_hi) if next_start >= h_lo else h_hi)
            else:
                win_lo, win_hi = max(0.0, prev_end - 1.5), min(total_dur, next_start + 1.5)

            win_asr = [aw for aw in asr_words if aw[2] >= win_lo and aw[1] <= win_hi] if win_hi > win_lo else []
            eff_hits_map = {k: (matched_doc[k][0], matched_doc[k][1], 1.0) for k in hits}
            if win_asr and (len(hits) > 0 or (win_hi - win_lo <= max(14.0, n_tok * 1.1))):
                for k in range(s_idx, e_idx):
                    if k in eff_hits_map:
                        continue
                    best_s, best_t = 0.0, None
                    dw = doc_flat[k]
                    for aw_tok, aw_st, aw_en in win_asr:
                        sc = _fuzzy_token_score(dw, aw_tok)
                        if sc > best_s:
                            best_s, best_t = sc, (aw_st, aw_en)
                    if best_s > 0.0 and best_t is not None:
                        eff_hits_map[k] = (best_t[0], best_t[1], best_s)

            # Re-cluster all matched/fuzzy hits to guarantee tight temporal coherence
            hit_keys = sorted(eff_hits_map)
            if len(hit_keys) > 1:
                tmp_md = {k: (eff_hits_map[k][0], eff_hits_map[k][1]) for k in hit_keys}
                hit_keys = _cluster_temporal_hits(hit_keys, tmp_md, doc_flat)

            eff_score = sum(eff_hits_map[k][2] for k in hit_keys) / n_tok
            content_idx = [k for k in range(s_idx, e_idx) if doc_flat[k] not in _STOPWORDS and len(doc_flat[k]) >= 2]
            content_set = set(content_idx)
            eff_content_hits = sum(eff_hits_map[k][2] for k in hit_keys if k in content_set)
            exact_content_hits = sum(1 for k in hit_keys if k in content_set and eff_hits_map[k][2] >= 0.99)
            content_frac = (eff_content_hits / len(content_idx)) if content_idx else eff_score
            min_content_ok = (
                (sum(1 for k in hit_keys if k in content_set) >= 2 and exact_content_hits >= 1)
                if len(content_idx) >= 2
                else (len(hit_keys) >= 1 and exact_content_hits >= 1)
            )

            if hit_keys:
                span_sec = max(eff_hits_map[k][1] for k in hit_keys) - min(eff_hits_map[k][0] for k in hit_keys)
                max_span = max(5.0, n_tok * 0.95 + 2.5)
            else:
                span_sec, max_span = 999.0, 0.0

            keep = (eff_score >= 0.30) and (content_frac >= 0.28) and min_content_ok and (span_sec <= max_span)
            hits = hit_keys

        if not keep:
            prev_dropped = True
            continue

        # Compute exact start/end from clustered matched/fuzzy ASR words in THIS sentence only
        times = [(eff_hits_map[k][0], eff_hits_map[k][1]) for k in hits if k in eff_hits_map]
        if not times:
            prev_dropped = True
            continue
        t_start = min(t[0] for t in times)
        t_end = max(t[1] for t in times)

        # Bounded edge extrapolation so unanchored leading/trailing words never spill into neighboring dropped speech
        lead_miss = min(hits) - s_idx
        tail_miss = (e_idx - 1) - max(hits)
        t_start = max(0.0, t_start - min(0.7, 0.25 * lead_miss))
        t_end = min(total_dur, t_end + min(0.7, 0.25 * tail_miss))
        if t_end <= t_start:
            prev_dropped = True
            continue

        kept_units.append({
            "text": unit_text,
            "start": round(t_start, 3),
            "end": round(t_end, 3),
            "break_before": prev_dropped,
        })
        prev_dropped = False

    if not kept_units:
        return [], asr_words, []

    speech_ts = get_speech_timestamps(torch.from_numpy(audio), vad_model, sampling_rate=TARGET_SR)
    return kept_units, asr_words, speech_ts


def group_sentences_into_clips(
    sent_units: List[dict],
    total_dur: float,
    pad_sec: float = 0.12,
) -> List[dict]:
    """Merge contiguous spoken sentences into <= 28s clips WITHOUT cutting mid-sentence."""
    if not sent_units:
        return []

    chunks: List[List[dict]] = []
    cur: List[dict] = []

    for u in sent_units:
        dur_u = u["end"] - u["start"]
        if dur_u > MAX_DIRECT_SEC:
            if cur:
                chunks.append(cur)
                cur = []
            # Skip single anomalous >28s sentence rather than slicing mid-sentence
            continue

        if not cur:
            cur = [u]
            continue

        gap = u["start"] - cur[-1]["end"]
        span = u["end"] - cur[0]["start"]
        if u.get("break_before") or gap > MAX_GAP_MERGE_SEC or span > MAX_CHUNK_SEC:
            chunks.append(cur)
            cur = [u]
        else:
            cur.append(u)

    if cur:
        chunks.append(cur)

    clips: List[dict] = []
    for idx, ch in enumerate(chunks):
        s = ch[0]["start"]
        e = ch[-1]["end"]
        lo = 0.0 if idx == 0 else (chunks[idx - 1][-1]["end"] + s) / 2
        hi = total_dur if idx == len(chunks) - 1 else (e + chunks[idx + 1][0]["start"]) / 2
        p_s = max(0.0, min(s, max(lo, s - pad_sec)))
        p_e = min(total_dur, max(e, min(hi, e + pad_sec)))
        clips.append({
            "start": p_s,
            "end": p_e,
            "text": clean_ws(" ".join(x["text"] for x in ch)),
        })
    return clips


def rebuild_doctor_dataset(
    source_dirs: List[str],
    doctor_id: str,
    batch_id: str,
    *,
    asr_model_name: str = "tiny.en",
    device: str = "cpu",
    compute_type: Optional[str] = None,
    limit: int = 0,
    max_identical_clips: int = 5,
    max_safety_clips: int = MAX_SAFETY_CLIPS_DEFAULT,
    recover_pid_date_matches: bool = False,
    allow_unprefixed: bool = False,
    min_snr_db: float = DEFAULT_MIN_SNR_DB,
    warn_snr_db: float = DEFAULT_WARN_SNR_DB,
    max_clip_ratio: float = MAX_CLIP_RATIO,
    pin_test_pids_from: Optional[str] = None,
    stratify: bool = True,
    normalize_all_caps: bool = False,
    chunk_wer_hard_drop: float = CHUNK_WER_HARD_DROP_THRESHOLD,
    chunk_wer_flag: float = CHUNK_WER_FLAG_THRESHOLD,
) -> Path:
    t0 = time.time()
    if device == "cuda":
        _preload_cublas_if_needed()

    qc_out_dir = Path("outputs") / "qc" / doctor_id / batch_id
    ds_root = Path("dataset") / doctor_id / batch_id
    staging = ds_root / "_staging"
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)

    df_raw = collect_sources(
        source_dirs,
        doctor_id,
        qc_out_dir,
        recover_pid_date_matches=recover_pid_date_matches,
        allow_unprefixed=allow_unprefixed,
    )
    if limit > 0:
        df_raw = df_raw.head(limit)
    if df_raw.empty:
        raise RuntimeError(f"No matched audio+text pairs found for {doctor_id}.")

    ctype = compute_type or ("float16" if device == "cuda" else "int8")
    asr_model = WhisperModel(asr_model_name, device=device, compute_type=ctype, cpu_threads=4)
    vad_model = load_silero_vad()
    align_suppress: Optional[List[int]] = None
    is_en_only = asr_model_name.endswith(".en") or "distil" in asr_model_name.lower()
    if not is_en_only and hasattr(asr_model, "hf_tokenizer"):
        try:
            en_ids = build_us_english_suppress_tokens(asr_model.hf_tokenizer)
            align_suppress = en_ids if en_ids else []
        except Exception:
            align_suppress = None

    kept_rows: List[dict] = []
    skipped_rows: List[dict] = []
    noise_rows: List[dict] = []
    chunk_wer_rows: List[dict] = []
    seen_md5: Dict[str, str] = {}

    for idx, row in df_raw.iterrows():
        stem = str(row["file_id"])
        filename = str(row["filename"])
        raw_text = _read_text_from_source(Path(row["text_path"]))
        units = split_clinical_sentences(raw_text)
        if not units:
            skipped_rows.append({"filename": filename, "reason": "empty_after_sentence_split"})
            continue

        try:
            audio = decode_audio_16k(row["audio_path"])
        except Exception as exc:
            skipped_rows.append({"filename": filename, "reason": f"decode_failed: {exc}"})
            continue

        total_dur = len(audio) / TARGET_SR
        if total_dur < MIN_DUR:
            skipped_rows.append({"filename": filename, "reason": "too_short"})
            continue

        try:
            sent_units, asr_words, speech_ts = align_spoken_sentences(
                audio, units, asr_model, vad_model, total_dur, suppress_tokens=align_suppress
            )
        except Exception as exc:
            print(f"[warn] align failed on rec {idx + 1}/{len(df_raw)}: {type(exc).__name__}: {exc}", flush=True)
            skipped_rows.append({"filename": filename, "reason": f"align_failed:{type(exc).__name__}"})
            continue
        if not sent_units:
            skipped_rows.append({"filename": filename, "reason": "no_spoken_sentences"})
            continue

        clips = group_sentences_into_clips(sent_units, total_dur)
        for c_idx, cl in enumerate(clips):
            s_smp = int(cl["start"] * TARGET_SR)
            e_smp = int(cl["end"] * TARGET_SR)
            dur = cl["end"] - cl["start"]
            clip = audio[s_smp:e_smp]
            text = cl["text"]

            if not text or has_foreign_script(text):
                skipped_rows.append({"filename": f"{filename}#seg{c_idx}", "reason": "empty_or_foreign"})
                continue
            if dur < MIN_DUR:
                skipped_rows.append({"filename": f"{filename}#seg{c_idx}", "reason": "too_short"})
                continue
            if dur > MAX_DIRECT_SEC:
                skipped_rows.append({"filename": f"{filename}#seg{c_idx}", "reason": "too_long"})
                continue

            nstats = compute_clip_noise_stats(clip, speech_ts, s_smp, e_smp, sr=TARGET_SR)
            rms_dbfs = float(nstats["rms_dbfs"] or -99.0)
            clip_ratio = float(nstats["clip_ratio"] or 0.0)
            snr_db = nstats["snr_db"]
            noise_flag = "low_snr_warn" if (snr_db is not None and snr_db < warn_snr_db) else ""
            if rms_dbfs < MIN_RMS_DBFS:
                skipped_rows.append({"filename": f"{filename}#seg{c_idx}", "reason": "low_rms_dbfs"})
                noise_rows.append({"stem": f"{stem}_seg_{c_idx:04d}", "source_file": filename, "duration": round(dur, 2), **nstats, "noise_flag": noise_flag, "rejected_reason": "low_rms_dbfs"})
                continue
            if max_clip_ratio > 0 and clip_ratio > max_clip_ratio:
                skipped_rows.append({"filename": f"{filename}#seg{c_idx}", "reason": "severe_clipping"})
                noise_rows.append({"stem": f"{stem}_seg_{c_idx:04d}", "source_file": filename, "duration": round(dur, 2), **nstats, "noise_flag": "clipping", "rejected_reason": "severe_clipping"})
                continue
            if min_snr_db > 0 and snr_db is not None and snr_db < min_snr_db:
                skipped_rows.append({"filename": f"{filename}#seg{c_idx}", "reason": "low_vad_snr"})
                noise_rows.append({"stem": f"{stem}_seg_{c_idx:04d}", "source_file": filename, "duration": round(dur, 2), **nstats, "noise_flag": "low_snr_drop", "rejected_reason": "low_vad_snr"})
                continue

            cps = len(text) / max(dur, 1e-6)
            if cps < MIN_CPS or cps > MAX_CPS:
                skipped_rows.append({"filename": f"{filename}#seg{c_idx}", "reason": "label_cps_out_of_range"})
                continue

            sr_vad = sd.speech_ratio_from_ts(speech_ts, s_smp, e_smp)
            if sr_vad < MIN_SPEECH_RATIO:
                skipped_rows.append({"filename": f"{filename}#seg{c_idx}", "reason": "mostly_silence_vad"})
                continue

            # Acoustic content-word overlap + word-count symmetry guard per clip
            win_asr = [w for w, st, en in asr_words if en >= cl["start"] - 0.3 and st <= cl["end"] + 0.3]
            asr_win_set = set(win_asr)
            ch_all = {x for w in text.split() for x in _norm_token_for_align(w, asr_set=asr_win_set) if len(x) > 2}
            ch_content = {x for x in ch_all if x not in _STOPWORDS}
            ch_toks = ch_content if len(ch_content) >= 2 else ch_all
            matched_cnt = 0.0
            for wt in ch_toks:
                if wt in asr_win_set:
                    matched_cnt += 1.0
                elif any(_fuzzy_token_score(wt, aw) > 0.0 for aw in win_asr):
                    matched_cnt += 0.8
            ov = matched_cnt / max(len(ch_toks), 1)
            ref_w_cnt = len(text.split())
            len_ratio = len(win_asr) / max(ref_w_cnt, 1)
            chunk_wer, wer_len_ratio = _score_chunk_wer(text, win_asr)
            clip_stem = f"{stem}_seg_{c_idx:04d}"
            wer_flags: List[str] = []
            if chunk_wer is not None and chunk_wer >= chunk_wer_flag:
                wer_flags.append("high_chunk_wer")
            extreme_wer_mismatch = (
                chunk_wer is not None
                and chunk_wer >= chunk_wer_hard_drop
                and ref_w_cnt >= 6
                and (wer_len_ratio < 0.45 or wer_len_ratio > 2.2)
            )
            if extreme_wer_mismatch:
                wer_flags.append("extreme_wer_alignment_drop")
            chunk_wer_rows.append({
                "stem": clip_stem,
                "source_file": filename,
                "duration_sec": round(dur, 2),
                "wer": chunk_wer if chunk_wer is not None else "",
                "length_ratio": wer_len_ratio,
                "flags": ";".join(wer_flags),
                "rejected": bool(extreme_wer_mismatch or len(win_asr) < 2 or ov < 0.32 or (ref_w_cnt >= 4 and (len_ratio < 0.40 or len_ratio > 2.2))),
                "reference": text,
                "asr_text": " ".join(win_asr),
            })
            if len(win_asr) < 2 or ov < 0.32 or (ref_w_cnt >= 4 and (len_ratio < 0.40 or len_ratio > 2.2)):
                skipped_rows.append({"filename": f"{filename}#seg{c_idx}", "reason": "acoustic_mismatch_or_macro"})
                continue
            if extreme_wer_mismatch:
                skipped_rows.append({"filename": f"{filename}#seg{c_idx}", "reason": "extreme_wer_alignment_drop"})
                continue

            if normalize_all_caps and _is_all_caps_label(text):
                text = _normalize_all_caps_text(text)

            wav_path = staging / f"{clip_stem}.wav"
            sf.write(str(wav_path), clip, TARGET_SR, subtype="PCM_16")
            md5 = hashlib.md5(wav_path.read_bytes()).hexdigest()
            if md5 in seen_md5:
                wav_path.unlink(missing_ok=True)
                skipped_rows.append({"filename": clip_stem, "reason": "duplicate_audio"})
                continue

            seen_md5[md5] = clip_stem
            noise_rows.append({
                "stem": clip_stem,
                "source_file": filename,
                "duration": round(dur, 2),
                **nstats,
                "noise_flag": noise_flag,
                "rejected_reason": "",
            })
            kept_rows.append({
                "file_name": f"{clip_stem}.wav",
                "transcription": text,
                "duration": round(dur, 2),
                "source_file": filename,
                "doctor_id": doctor_id,
                "patient_group": pdd.extract_patient_group(filename),
                "staging_wav": str(wav_path),
            })

        if (idx + 1) % 25 == 0 or (idx + 1) == len(df_raw):
            mins = sum(r["duration"] for r in kept_rows) / 60.0
            print(f"[{doctor_id}] [{idx + 1}/{len(df_raw)}] kept={len(kept_rows)} ({mins:.1f}m) elapsed={time.time() - t0:.1f}s", flush=True)
        if (idx + 1) % 40 == 0:
            gc.collect()

    if not kept_rows:
        raise RuntimeError(f"No valid clips produced for {doctor_id}/{batch_id}.")

    pinned_test_groups: set[str] = set()
    if pin_test_pids_from:
        pin_path = Path(pin_test_pids_from)
        if not pin_path.is_file():
            raise FileNotFoundError(f"--pin-test-pids-from not found: {pin_path}")
        pdf = pd.read_csv(pin_path, dtype=str, keep_default_na=False)
        if "source_file" not in pdf.columns:
            raise ValueError(f"{pin_path} missing required 'source_file' column")
        pinned_test_groups = {pdd.extract_patient_group(s) for s in pdf["source_file"]}
        print(f"[{doctor_id}] Pinning {len(pinned_test_groups)} prior test patient group(s) from {pin_path}", flush=True)

    df_clips = pd.DataFrame(kept_rows)
    if stratify and not pinned_test_groups:
        df_split = stratify_patient_splits(df_clips, seed=42)
    else:
        df_split = pdd.assign_balanced_patient_splits(df_clips, n_trials=200, pinned_test_groups=pinned_test_groups or None)

    # Cap over-represented exact repeated boilerplate texts in train split ONLY,
    # while exempting short clinically critical safety phrases (NKDA / Allergies / Denies).
    if max_identical_clips > 0:
        tr_seen: Counter = Counter()
        drop_idx: List[int] = []
        for row_idx, r in df_split[df_split["split"] == "train"].iterrows():
            txt = str(r["transcription"])
            key = clean_ws(txt).lower()
            tr_seen[key] += 1
            cap = max_safety_clips if _is_clinical_safety_phrase(txt) else max_identical_clips
            if cap > 0 and tr_seen[key] > cap:
                drop_idx.append(row_idx)
                Path(str(r["staging_wav"])).unlink(missing_ok=True)
                skipped_rows.append({"filename": str(r["file_name"]), "reason": "overrepresented_boilerplate"})
        if drop_idx:
            df_split = df_split.drop(index=drop_idx).reset_index(drop=True)

    qc_out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(skipped_rows, columns=["filename", "reason"]).to_csv(qc_out_dir / "skipped.csv", index=False, encoding="utf-8")
    if noise_rows:
        pd.DataFrame(noise_rows).to_csv(qc_out_dir / "clip_noise_report.csv", index=False, encoding="utf-8")
    if chunk_wer_rows:
        pd.DataFrame(chunk_wer_rows).to_csv(qc_out_dir / "chunk_wer_report.csv", index=False, encoding="utf-8")
    print(f"[{doctor_id}] Skip counts: {Counter(r['reason'] for r in skipped_rows)}", flush=True)

    split_summary: Dict[str, dict] = {}
    split_pids: Dict[str, set] = {}
    for split in ("train", "validation", "test"):
        sp_dir = ds_root / split
        if sp_dir.exists():
            shutil.rmtree(sp_dir)
        sp_dir.mkdir(parents=True, exist_ok=True)
        sub = df_split[df_split["split"] == split].reset_index(drop=True)
        meta_rows = []
        for _, r in sub.iterrows():
            shutil.move(str(r["staging_wav"]), str(sp_dir / r["file_name"]))
            meta_rows.append({
                "file_name": r["file_name"],
                "transcription": r["transcription"],
                "duration": r["duration"],
                "source_file": r["source_file"],
                "doctor_id": doctor_id,
            })
        pd.DataFrame(meta_rows).to_csv(sp_dir / "metadata.csv", index=False, encoding="utf-8")
        mins = sub["duration"].sum() / 60.0
        split_pids[split] = set(sub["patient_group"])
        all_caps_n = sum(1 for t in sub["transcription"].astype(str) if _is_all_caps_label(t))
        split_summary[split] = {
            "clips": int(len(sub)),
            "patients": int(sub["patient_group"].nunique()),
            "sources": int(sub["source_file"].nunique()),
            "minutes": round(float(mins), 2),
            "hours": round(float(mins / 60.0), 3),
            "all_caps_clips": int(all_caps_n),
        }
        if all_caps_n:
            print(f"  WARNING [{split}]: {all_caps_n} ALL-CAPS label(s) (pass --normalize-all-caps to convert).", flush=True)
        print(f"  [{split:10s}] clips={len(sub):4d} | patients={sub['patient_group'].nunique():3d} | {mins:.2f} min ({mins / 60:.2f} hrs)", flush=True)

    # Assert zero patient-ID leakage across splits
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = split_pids[a] & split_pids[b]
        if overlap:
            raise RuntimeError(f"Patient-ID leakage between {a} and {b}: {len(overlap)} shared IDs!")

    audit = {
        "doctor_id": doctor_id,
        "batch_id": batch_id,
        "asr_model": asr_model_name,
        "recover_pid_date_matches": bool(recover_pid_date_matches),
        "min_snr_db": min_snr_db,
        "warn_snr_db": warn_snr_db,
        "max_clip_ratio": max_clip_ratio,
        "max_identical_clips": max_identical_clips,
        "max_safety_clips": max_safety_clips,
        "stratify": bool(stratify and not pinned_test_groups),
        "normalize_all_caps": bool(normalize_all_caps),
        "chunk_wer_hard_drop": chunk_wer_hard_drop,
        "chunk_wer_flag": chunk_wer_flag,
        "skip_counts": dict(Counter(r["reason"] for r in skipped_rows)),
        "splits": split_summary,
        "patient_leakage_count": 0,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (qc_out_dir / "split_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    shutil.rmtree(staging, ignore_errors=True)
    print(f"Done rebuilding {ds_root} in {time.time() - t0:.1f}s!")
    return ds_root


def main() -> int:
    ap = argparse.ArgumentParser(description="Clean sentence-level Whisper dataset rebuilder.")
    ap.add_argument("--doctor", required=True, help="Doctor ID (e.g. DC-22089, DC-22380)")
    ap.add_argument("--batch", default="clean_v2", help="Output batch name under dataset/<doctor>/")
    ap.add_argument("--sources", nargs="+", required=True, help="One or more input folders containing audio & .docx/.txt")
    ap.add_argument("--asr-model", default="tiny.en", help="Alignment ASR model (tiny.en for CPU, large-v3-turbo for GPU)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--compute-type", default=None)
    ap.add_argument("--limit", type=int, default=0, help="Optional limit on matched recordings for dry-run")
    ap.add_argument(
        "--max-identical-clips",
        type=int,
        default=5,
        help="Max identical repeated clip transcripts kept in train/ to prevent macro overfitting (0=off)",
    )
    ap.add_argument(
        "--recover-pid-date-matches",
        action="store_true",
        help="Also match trailing URGENT suffixes and unique 1-to-1 (patient_id, date) short-named docs in same folder",
    )
    ap.add_argument(
        "--allow-unprefixed",
        action="store_true",
        help="Allow matching audio/text pairs that do not start with '<doctor_id>_' (use only for single-doctor folders)",
    )
    ap.add_argument(
        "--min-snr-db",
        type=float,
        default=DEFAULT_MIN_SNR_DB,
        help="Reject clips whose true VAD non-speech SNR is below this dB (0=off, default: 8.0)",
    )
    ap.add_argument(
        "--warn-snr-db",
        type=float,
        default=DEFAULT_WARN_SNR_DB,
        help="Flag clips in clip_noise_report.csv below this SNR dB (default: 14.0)",
    )
    ap.add_argument(
        "--max-clip-ratio",
        type=float,
        default=MAX_CLIP_RATIO,
        help="Reject clips with severe digital clipping above this ratio (default: 0.05)",
    )
    ap.add_argument(
        "--max-safety-clips",
        type=int,
        default=MAX_SAFETY_CLIPS_DEFAULT,
        help="Separate higher train cap for short clinical safety/allergy phrases (NKDA/Denies; default: 40, 0=uncapped)",
    )
    ap.add_argument(
        "--no-stratify",
        action="store_true",
        help="Disable 4-stratum patient-ID-disjoint splitting (nkda, alg_other, hdr, body)",
    )
    ap.add_argument(
        "--normalize-all-caps",
        action="store_true",
        help="Convert pure ALL-CAPS transcripts to sentence case while preserving clinical acronyms",
    )
    ap.add_argument(
        "--chunk-wer-hard-drop",
        type=float,
        default=CHUNK_WER_HARD_DROP_THRESHOLD,
        help="Hard-drop chunk only if WER >= threshold AND length_ratio is extreme (<0.45 or >2.2; default: 0.85)",
    )
    ap.add_argument(
        "--chunk-wer-flag",
        type=float,
        default=CHUNK_WER_FLAG_THRESHOLD,
        help="Flag chunk in chunk_wer_report.csv when WER >= threshold (default: 0.45)",
    )
    ap.add_argument(
        "--pin-test-pids-from",
        default=None,
        help="Optional prior test/metadata.csv whose patient IDs are locked into test/ for apples-to-apples eval",
    )
    args = ap.parse_args()

    rebuild_doctor_dataset(
        args.sources,
        args.doctor,
        args.batch,
        asr_model_name=args.asr_model,
        device=args.device,
        compute_type=args.compute_type,
        limit=args.limit,
        max_identical_clips=args.max_identical_clips,
        max_safety_clips=args.max_safety_clips,
        recover_pid_date_matches=args.recover_pid_date_matches,
        allow_unprefixed=args.allow_unprefixed,
        min_snr_db=args.min_snr_db,
        warn_snr_db=args.warn_snr_db,
        max_clip_ratio=args.max_clip_ratio,
        pin_test_pids_from=args.pin_test_pids_from,
        stratify=not args.no_stratify,
        normalize_all_caps=args.normalize_all_caps,
        chunk_wer_hard_drop=args.chunk_wer_hard_drop,
        chunk_wer_flag=args.chunk_wer_flag,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
