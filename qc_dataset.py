"""
qc_dataset.py: Quality Control (QC) pipeline for already-split Whisper fine-tuning datasets
(doctor dictation).

Features:
  - Pairs audio (.wav/.mp3/.m4a/.mp4) and transcripts (.txt/.docx/.json) by base name.
  - Handles spoken-form (dictation commands, spelled-out names, abbreviations) vs written-form
    differences symmetrically for metrics without modifying transcripts for metric purposes.
  - Computes acoustic, VAD, Whisper token, ASR baseline (faster-whisper with word timestamps,
    cached to disk), WER/CER, punctuation consistency, and header character similarity.
  - Safe deletion: DRY RUN by default; --apply moves rejected pairs to quarantine/ atomically;
    --hard_delete requires --apply + explicit confirmation. Writes rejected.csv BEFORE touching files.
  - Minimal fixes (whitespace, smart quotes, NBSP, footer) on kept .txt files with backup.
  - Per-doctor and overall reports, PNG histograms, and review_samples/.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import logging
import math
import random
import re
import shutil
import subprocess
import traceback
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from jiwer import cer as jiwer_cer
from jiwer import wer as jiwer_wer
from silero_vad import get_speech_timestamps, load_silero_vad
from tqdm import tqdm
from transformers import WhisperTokenizerFast

# =============================================================================
# CENTRALIZED THRESHOLD & PIPELINE CONFIG
# =============================================================================
CONFIG: dict[str, Any] = {
    "target_sr": 16000,
    "audio_exts": (".wav", ".mp3", ".m4a", ".mp4"),
    "text_exts": (".txt", ".docx", ".json"),
    # Reject thresholds
    "min_duration_sec": 1.5,
    "max_duration_sec": 30.0,
    "min_speech_ratio": 0.20,
    "min_rms_dbfs": -50.0,
    "hallucination_speech_ratio": 0.35,
    "min_words_long_audio": 2,
    "long_audio_word_check_sec": 3.0,
    "max_whisper_tokens": 440,
    "severe_clip_ratio": 0.05,
    "clip_amplitude_threshold": 0.99,
    # Flag-only thresholds
    "default_min_wps": 1.0,
    "default_max_wps": 4.0,
    "wps_low_pct": 5.0,
    "wps_high_pct": 95.0,
    "flag_wer_threshold": 0.45,
    "flag_header_sim_threshold": 0.30,
    "flag_clip_ratio_low": 0.01,
    "outlier_low_pct": 1.0,
    "outlier_high_pct": 99.0,
    # Dictation commands (symmetric removal for WER/CER)
    "dictation_commands": [
        "open parenthesis",
        "close parenthesis",
        "question mark",
        "new paragraph",
        "new line",
        "semicolon",
        "period",
        "comma",
        "colon",
    ],
    # Report warnings
    "doctor_reject_warn_pct": 15.0,
    "review_samples_per_flag": 10,
    "random_seed": 42,
}

HALLUCINATION_PHRASES = {
    "thank you",
    "thank you.",
    "thank you very much",
    "thanks for watching",
    "thanks for watching.",
    "thank you for watching",
    "please subscribe",
    "bye",
    "you",
}

LETTER_WORD_MAP = {
    "ay": "a", "eh": "a",
    "bee": "b",
    "see": "c", "sea": "c",
    "dee": "d",
    "ee": "e",
    "ef": "f",
    "gee": "g",
    "aitch": "h",
    "eye": "i",
    "jay": "j",
    "kay": "k",
    "el": "l",
    "em": "m",
    "en": "n",
    "oh": "o",
    "pee": "p",
    "cue": "q", "queue": "q",
    "are": "r",
    "ess": "s",
    "tee": "t",
    "you": "u",
    "vee": "v",
    "ex": "x",
    "why": "y",
    "zee": "z", "zed": "z",
}

DATE_RE = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")
FOOTER_RE = re.compile(r"^[A-Z]{2,5}/pmt\s+dictated\s+but\s+not\s+proofread\.?$", re.IGNORECASE | re.MULTILINE)
SEG_INDEX_RE = re.compile(r"(?:_seg_|_)(\d+)$")
DOCTOR_PREFIX_RE = re.compile(r"^([A-Za-z]+-\d+)_")
CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
LITERAL_CMD_RE = re.compile(r"\b(?:period|comma)\b", re.IGNORECASE)


# =============================================================================
# PAIRING & TRANSCRIPT READING
# =============================================================================
def pair_files(audio_dir: Path, text_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pair audio and transcript files by base name (stem)."""
    audio_map: dict[str, Path] = {}
    dup_audio: list[Path] = []
    if audio_dir.exists():
        for p in sorted(audio_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in CONFIG["audio_exts"]:
                if p.stem in audio_map:
                    dup_audio.append(p)
                else:
                    audio_map[p.stem] = p

    text_map: dict[str, Path] = {}
    dup_text: list[Path] = []
    if text_dir.exists():
        for p in sorted(text_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in CONFIG["text_exts"]:
                if p.stem in text_map:
                    dup_text.append(p)
                else:
                    text_map[p.stem] = p

    pairs: list[dict[str, Any]] = []
    orphans: list[dict[str, Any]] = []
    for stem in sorted(set(audio_map.keys()) | set(text_map.keys())):
        ap = audio_map.get(stem)
        tp = text_map.get(stem)
        if ap and tp:
            pairs.append({"stem": stem, "audio_path": ap, "text_path": tp})
        elif ap:
            orphans.append({"stem": stem, "audio_path": ap, "text_path": None, "reason": "orphan_audio"})
        else:
            orphans.append({"stem": stem, "audio_path": None, "text_path": tp, "reason": "orphan_text"})

    for p in dup_audio:
        orphans.append({"stem": p.stem, "audio_path": p, "text_path": None, "reason": "orphan_audio"})
    for p in dup_text:
        orphans.append({"stem": p.stem, "audio_path": None, "text_path": p, "reason": "orphan_text"})
    return pairs, orphans


def read_transcript_file(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".txt":
        return path.read_text(encoding="utf-8-sig")
    if ext == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, str):
            return data
        if isinstance(data, dict):
            for k in ("text", "transcription", "transcript", "sentence"):
                if k in data and isinstance(data[k], str):
                    return data[k]
        raise ValueError(f"Unsupported JSON transcript structure in {path}")
    if ext == ".docx":
        with zipfile.ZipFile(path, "r") as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        paras = ["".join(t.text for t in p.findall(".//w:t", ns) if t.text) for p in root.findall(".//w:p", ns)]
        return "\n".join(p for p in paras if p)
    raise ValueError(f"Unsupported transcript extension: {ext}")


def clean_kept_text(text: str) -> str:
    """Minimal safe fixes for kept transcripts: whitespace, smart quotes, NBSP, footer."""
    text = text.replace("\u00a0", " ")
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = FOOTER_RE.sub("", text)
    return re.sub(r"[ \t\r\n]+", " ", text).strip()


def load_abbrev_map(path: Path | None) -> dict[str, str]:
    if path and path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {str(k).lower(): str(v).lower() for k, v in raw.items()}
    return {}


# =============================================================================
# SPOKEN-FORM vs WRITTEN-FORM NORMALIZATION
# =============================================================================
def strip_dictation_commands(text: str, commands: list[str] | None = None) -> str:
    """Symmetrically remove dictation command words/phrases before WER/CER."""
    cmds = commands if commands is not None else CONFIG["dictation_commands"]
    s = text.lower()
    # Sort longest-first so multi-word commands match before single words
    for cmd in sorted(cmds, key=len, reverse=True):
        s = re.sub(rf"\b{re.escape(cmd.lower())}\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def expand_abbreviations(text: str, abbrev_map: dict[str, str] | None) -> str:
    if not abbrev_map:
        return text
    out = []
    for tok in text.split():
        core = re.sub(r"^[^\w/]+|[^\w/]+$", "", tok.lower())
        if core in abbrev_map:
            out.append(abbrev_map[core])
        else:
            out.append(tok)
    return " ".join(out)


def _token_to_letter(tok: str, allow_letter_words: bool = True) -> str | None:
    """Map a single-letter token ('L', 'L.', 'L-') or phonetic letter word ('bee') to a-z."""
    clean = re.sub(r"[^a-z]", "", tok.lower())
    if len(clean) == 1 and clean.isalpha():
        return clean
    if allow_letter_words and clean in LETTER_WORD_MAP:
        return LETTER_WORD_MAP[clean]
    return None


def collapse_spelled_runs(text: str, deduplicate_repeats: bool = True) -> tuple[str, dict[str, Any]]:
    """Collapse runs of single letters / letter words ('L I N D A', 'L.I.N.D.A.', 'double s') into words.

    Returns (collapsed_text, stats) where stats describes letter runs found (for name-style).
    """
    # Split hyphenated single-letter runs like L-I-N-D-A into separate tokens first
    pre = re.sub(r"\b([A-Za-z])(?:-([A-Za-z]))+\b", lambda m: " ".join(m.group(0).split("-")), text)
    # Split dotted single letters like L.I.N.D.A.
    pre = re.sub(r"\b([A-Za-z]\.){2,}", lambda m: " ".join(ch for ch in m.group(0) if ch.isalpha()), pre)
    tokens = pre.split()

    out_tokens: list[str] = []
    i = 0
    letter_runs: list[int] = []
    multi_word_count = 0

    while i < len(tokens):
        # Handle "double <letter>"
        if i + 1 < len(tokens) and tokens[i].lower() == "double":
            nxt = _token_to_letter(tokens[i + 1], allow_letter_words=True)
            if nxt:
                # Start or continue a letter run
                run_letters = [nxt, nxt]
                j = i + 2
                while j < len(tokens):
                    if j + 1 < len(tokens) and tokens[j].lower() == "double":
                        nxt2 = _token_to_letter(tokens[j + 1], allow_letter_words=True)
                        if nxt2:
                            run_letters.extend([nxt2, nxt2])
                            j += 2
                            continue
                    lt = _token_to_letter(tokens[j], allow_letter_words=True)
                    if lt:
                        run_letters.append(lt)
                        j += 1
                    else:
                        break
                word = "".join(run_letters)
                letter_runs.append(len(run_letters))
                if not (deduplicate_repeats and out_tokens and out_tokens[-1].lower() == word):
                    out_tokens.append(word)
                i = j
                continue

        # Check for a run of >= 2 letter tokens (single letters, or letter-words inside a run)
        lt0 = _token_to_letter(tokens[i], allow_letter_words=False)
        if lt0 is not None:
            run_letters = [lt0]
            j = i + 1
            while j < len(tokens):
                if j + 1 < len(tokens) and tokens[j].lower() == "double":
                    nxt2 = _token_to_letter(tokens[j + 1], allow_letter_words=True)
                    if nxt2:
                        run_letters.extend([nxt2, nxt2])
                        j += 2
                        continue
                lt = _token_to_letter(tokens[j], allow_letter_words=True)
                if lt:
                    run_letters.append(lt)
                    j += 1
                else:
                    break
            if len(run_letters) >= 2:
                word = "".join(run_letters)
                letter_runs.append(len(run_letters))
                if not (deduplicate_repeats and out_tokens and out_tokens[-1].lower() == word):
                    out_tokens.append(word)
                i = j
                continue

        tok_clean = re.sub(r"[^\w']", "", tokens[i].lower())
        if len(tok_clean) > 1:
            multi_word_count += 1
        out_tokens.append(tokens[i])
        i += 1

    # Handle "Weiss W E I S S" -> out_tokens has ["Weiss", "weiss"]
    if deduplicate_repeats and len(out_tokens) >= 2:
        deduped: list[str] = []
        for t in out_tokens:
            if deduped and re.sub(r"[^\w]", "", deduped[-1].lower()) == re.sub(r"[^\w]", "", t.lower()):
                continue
            deduped.append(t)
        out_tokens = deduped

    return " ".join(out_tokens), {
        "num_letter_runs": len(letter_runs),
        "total_spelled_letters": sum(letter_runs),
        "multi_word_count": multi_word_count,
    }


def normalize_for_wer(
    text: str,
    abbrev_map: dict[str, str] | None = None,
    collapse_spelling: bool = False,
) -> str:
    """Normalize text for WER/CER: strip commands, optionally collapse spelling, expand abbrevs, strip punct."""
    s = clean_kept_text(text)
    s = strip_dictation_commands(s)
    if collapse_spelling:
        s, _ = collapse_spelled_runs(s)
    s = expand_abbreviations(s, abbrev_map)
    s = s.lower()
    s = re.sub(r"[^\w\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def punctuation_consistency(base_text: str, ref_text: str) -> tuple[int, int, bool]:
    """Compare spoken 'period'/'.' count in baseline vs '.' count in transcript."""
    n_spoken = len(re.findall(r"\bperiod\b", base_text, re.IGNORECASE))
    n_spoken += len(re.findall(r"(?<!\d)\.(?!\d)", base_text))
    n_written = len(re.findall(r"(?<!\d)\.(?!\d)", ref_text))
    mismatch = abs(n_spoken - n_written) > max(2, 0.3 * n_written)
    return n_spoken, n_written, mismatch


# =============================================================================
# HEADER, NAME-STYLE & BODY WER
# =============================================================================
def extract_doctor_id(stem: str, audio_dir: Path) -> str:
    m = DOCTOR_PREFIX_RE.match(stem)
    if m:
        return m.group(1)
    if audio_dir.name.lower() in ("audio", "wav", "wavs") and audio_dir.parent.name:
        return audio_dir.parent.name
    return "default"


def is_first_chunk(stem: str) -> bool:
    m = SEG_INDEX_RE.search(stem)
    return True if not m else int(m.group(1)) == 0


def split_header_and_body(text: str) -> tuple[str, str, bool]:
    m = DATE_RE.search(text)
    if not m:
        return "", text, False
    end_idx = m.end()
    visit_m = re.match(r"^\s*(?:[A-Z]{1,4}\s*:)?", text[end_idx:])
    if visit_m:
        end_idx += visit_m.end()
    return text[:end_idx].strip(), text[end_idx:].strip(), True


def extract_ref_name_before_date(text: str) -> str:
    hdr, _, has_date = split_header_and_body(text)
    if not has_date:
        return ""
    name_part = DATE_RE.split(hdr)[0].strip()
    name_part = re.sub(r"^(?:NEW PATIENT EVALUATION|EVALUATION|CONSULT)\s+", "", name_part, flags=re.IGNORECASE)
    return name_part.strip()


def classify_name_style_from_baseline(base_text: str, is_first: bool) -> str:
    """Classify name style using the baseline output's letter-run pattern in the opening span."""
    if not is_first or not base_text.strip():
        return "unknown"
    # Inspect the portion before the first date, or first 15 tokens
    m = DATE_RE.search(base_text)
    opening = base_text[: m.start()].strip() if m else " ".join(base_text.split()[:15])
    if not opening:
        return "unknown"
    _, stats = collapse_spelled_runs(opening, deduplicate_repeats=False)
    runs = stats["num_letter_runs"]
    multi = stats["multi_word_count"]
    if runs >= 1 and multi == 0:
        return "letters"
    if runs >= 1 and multi >= 1:
        return "mixed"
    if runs == 0 and multi >= 1:
        return "spoken"
    return "unknown"


def header_char_similarity(ref_name: str, base_header_text: str) -> float:
    """Letters-only lowercase character similarity between reference name and collapsed baseline."""
    collapsed, _ = collapse_spelled_runs(strip_dictation_commands(base_header_text))
    ref_letters = re.sub(r"[^a-z]", "", ref_name.lower())
    hyp_letters = re.sub(r"[^a-z]", "", collapsed.lower())
    if not ref_letters and not hyp_letters:
        return 1.0
    if not ref_letters or not hyp_letters:
        return 0.0
    return float(difflib.SequenceMatcher(None, ref_letters, hyp_letters).ratio())


def has_unusual_chars(text: str) -> bool:
    if CONTROL_CHAR_RE.search(text):
        return True
    cleaned = text.replace("\u00a0", " ").replace("\u2018", "'").replace("\u2019", "'")
    cleaned = cleaned.replace("\u201c", '"').replace("\u201d", '"')
    return any(ord(ch) > 127 for ch in cleaned)


# =============================================================================
# AUDIO DECODING, VAD & ASR
# =============================================================================
def decode_audio(path: Path, target_sr: int) -> tuple[np.ndarray, int, int, float]:
    orig_sr, orig_ch, dur = 0, 0, 0.0
    try:
        info = sf.info(str(path))
        orig_sr, orig_ch, dur = int(info.samplerate), int(info.channels), float(info.duration)
        if orig_sr == target_sr:
            data, _ = sf.read(str(path), dtype="float32", always_2d=True)
            mono = data.mean(axis=1).astype(np.float32)
            return mono, orig_sr, orig_ch, len(mono) / float(target_sr)
    except Exception:
        pass

    if orig_sr == 0 or orig_ch == 0:
        probe = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=sample_rate,channels",
                "-of", "json", str(path),
            ],
            stderr=subprocess.STDOUT,
        )
        streams = json.loads(probe.decode("utf-8")).get("streams", [])
        if not streams:
            raise RuntimeError("No audio stream found")
        orig_sr = int(streams[0].get("sample_rate", target_sr))
        orig_ch = int(streams[0].get("channels", 1))

    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(target_sr), "-"],
        stderr=subprocess.PIPE,
    )
    if not raw:
        raise RuntimeError("Decoded 0 bytes")
    mono = np.frombuffer(raw, dtype=np.float32).copy()
    return mono, orig_sr, orig_ch, len(mono) / float(target_sr)


def adaptive_energy_vad_ratio(mono: np.ndarray, sr: int) -> float:
    win = max(int(0.03 * sr), 1)
    n_frames = len(mono) // win
    if n_frames == 0:
        return 0.0
    frames = mono[: n_frames * win].reshape(n_frames, win)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    thresh = max(float(np.percentile(rms, 15)) * 2.5, 0.005)
    return float(np.mean(rms > thresh))


def compute_speech_ratio(mono: np.ndarray, sr: int, vad_model: Any) -> float:
    if len(mono) == 0:
        return 0.0
    if vad_model is not None:
        try:
            ts = get_speech_timestamps(torch.from_numpy(mono), vad_model, sampling_rate=sr)
            return min(1.0, max(0.0, sum(int(t["end"]) - int(t["start"]) for t in ts) / float(len(mono))))
        except Exception:
            pass
    return adaptive_energy_vad_ratio(mono, sr)


def is_hallucination(asr_text: str) -> bool:
    norm = re.sub(r"[^\w\s]", "", asr_text.lower()).strip()
    if not norm or norm in HALLUCINATION_PHRASES:
        return True
    words = norm.split()
    if len(words) >= 6:
        for n in (2, 3):
            grams = [tuple(words[i: i + n]) for i in range(len(words) - n + 1)]
            if grams:
                cnt = Counter(grams).most_common(1)[0][1]
                if cnt >= 3 and (cnt * n) / len(words) >= 0.5:
                    return True
    return False


def transcribe_cached(
    mono: np.ndarray,
    audio_md5: str,
    cache_dir: Path,
    asr_model: WhisperModel | None,
    lang: str,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Run faster-whisper with word timestamps and disk cache."""
    cache_path = cache_dir / f"{audio_md5}.json"
    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data.get("text", ""), data.get("detected_lang", lang), data.get("words", [])

    if asr_model is None:
        return "", lang, []

    detected_lang = lang
    try:
        lang_code, prob, _ = asr_model.detect_language(mono)
        if lang_code and prob > 0.5:
            detected_lang = lang_code
    except Exception:
        pass

    segs, info = asr_model.transcribe(
        mono,
        language=lang,
        condition_on_previous_text=False,
        word_timestamps=True,
        vad_filter=False,
    )
    texts, words_out = [], []
    for s in segs:
        if s.text:
            texts.append(s.text.strip())
        for w in (s.words or []):
            words_out.append({"word": w.word.strip(), "start": float(w.start), "end": float(w.end)})
    full_text = " ".join(texts).strip()
    if detected_lang == lang and getattr(info, "language", None):
        detected_lang = info.language

    cache_path.write_text(
        json.dumps({"text": full_text, "detected_lang": detected_lang, "words": words_out}, ensure_ascii=False),
        encoding="utf-8",
    )
    return full_text, detected_lang, words_out


# =============================================================================
# SAFE QUARANTINE / DELETE & VERIFICATION
# =============================================================================
def atomic_move_pair(audio_path: Path | None, text_path: Path | None, dest_dir: Path) -> tuple[Path | None, Path | None]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    moved_a, moved_t = None, None
    try:
        if audio_path and audio_path.exists():
            target_a = dest_dir / audio_path.name
            shutil.move(str(audio_path), str(target_a))
            moved_a = target_a
        if text_path and text_path.exists():
            target_t = dest_dir / text_path.name
            shutil.move(str(text_path), str(target_t))
            moved_t = target_t
        return moved_a, moved_t
    except Exception:
        if moved_a and moved_a.exists() and audio_path:
            try:
                shutil.move(str(moved_a), str(audio_path))
            except Exception:
                pass
        if moved_t and moved_t.exists() and text_path:
            try:
                shutil.move(str(moved_t), str(text_path))
            except Exception:
                pass
        raise


def atomic_delete_pair(audio_path: Path | None, text_path: Path | None) -> None:
    a_bak = audio_path.read_bytes() if (audio_path and audio_path.exists()) else None
    try:
        if audio_path and audio_path.exists():
            audio_path.unlink()
        if text_path and text_path.exists():
            text_path.unlink()
    except Exception:
        if audio_path and not audio_path.exists() and a_bak is not None:
            audio_path.write_bytes(a_bak)
        raise


def verify_one_to_one(audio_dir: Path, text_dir: Path) -> tuple[int, list[str], list[str]]:
    pairs, orphans = pair_files(audio_dir, text_dir)
    return (
        len(pairs),
        [o["audio_path"].name for o in orphans if o["reason"] == "orphan_audio"],
        [o["text_path"].name for o in orphans if o["reason"] == "orphan_text"],
    )


# =============================================================================
# REPORTING & HISTOGRAMS
# =============================================================================
def save_histograms(df_all: pd.DataFrame, out_dir: Path) -> None:
    for col, xlabel, fname in (
        ("duration", "Clip Duration (s)", "hist_duration.png"),
        ("words_per_sec", "Words per Second (baseline speech)", "hist_wps.png"),
        ("speech_ratio", "Speech Ratio", "hist_speech_ratio.png"),
        ("wer", "Baseline WER (symmetric norm)", "hist_wer.png"),
    ):
        vals = pd.to_numeric(df_all[col], errors="coerce").dropna()
        if vals.empty:
            continue
        plt.figure(figsize=(7, 4))
        plt.hist(vals, bins=30, edgecolor="black", alpha=0.8)
        plt.title(f"Distribution: {xlabel}")
        plt.xlabel(xlabel)
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(out_dir / fname, dpi=150)
        plt.close()


def percentile_table(df_sub: pd.DataFrame) -> pd.DataFrame:
    pcts = [1, 5, 50, 95, 99]
    rows = []
    for col in ("duration", "speech_ratio", "words_per_sec", "wer"):
        vals = pd.to_numeric(df_sub[col], errors="coerce").dropna()
        if vals.empty:
            continue
        q = np.percentile(vals, pcts)
        rows.append({"metric": col, **{f"p{p}": round(float(v), 3) for p, v in zip(pcts, q)}})
    return pd.DataFrame(rows)


def build_report(df_all: pd.DataFrame, out_dir: Path, apply_mode: bool) -> str:
    lines = [f"# Whisper Dataset QC Report ({'APPLIED' if apply_mode else 'DRY RUN'})\n"]
    doctors = sorted(df_all["doctor"].unique().tolist())
    scopes = [("OVERALL", df_all)]
    if len(doctors) > 1:
        scopes += [(f"Doctor: {d}", df_all[df_all["doctor"] == d]) for d in doctors]

    for title, sub in scopes:
        total = len(sub)
        rej = sub[sub["rejected"]]
        kept = sub[~sub["rejected"]]
        flagged = sub[sub["flags"] != ""]
        hrs_before = sub["duration"].fillna(0).sum() / 3600.0
        hrs_after = kept["duration"].fillna(0).sum() / 3600.0
        rej_pct = (100.0 * len(rej) / total) if total else 0.0

        lines.append(f"## {title}")
        lines.append(f"- Total: **{total}** | Kept: **{len(kept)}** | Rejected: **{len(rej)} ({rej_pct:.1f}%)** | Flagged: **{len(flagged)}**")
        lines.append(f"- Hours before: **{hrs_before:.2f} h** | Hours after: **{hrs_after:.2f} h**")
        if title.startswith("Doctor:") and rej_pct > CONFIG["doctor_reject_warn_pct"]:
            w = f"WARNING: {title} rejected {rej_pct:.1f}% (> {CONFIG['doctor_reject_warn_pct']}%)"
            lines.append(f"- **{w}**")
            print(f"[WARN] {w}")

        if not rej.empty:
            lines.append("- Rejected by reason:")
            for rsn, cnt in rej["reject_reason"].value_counts().items():
                lines.append(f"  - `{rsn}`: {cnt}")

        if not flagged.empty:
            fc = Counter(f for s in flagged["flags"] for f in s.split(";") if f)
            lines.append("- Flagged by reason:")
            for flg, cnt in fc.most_common():
                lines.append(f"  - `{flg}`: {cnt}")

        pt = percentile_table(sub)
        if not pt.empty:
            lines.append("\n| metric | p1 | p5 | p50 | p95 | p99 |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
            for _, pr in pt.iterrows():
                lines.append(f"| {pr['metric']} | {pr['p1']} | {pr['p5']} | {pr['p50']} | {pr['p95']} | {pr['p99']} |")

        firsts = sub[sub["is_first_chunk"] == True]  # noqa: E712
        if not firsts.empty:
            lines.append("\n- Name-style share & header similarity (first chunks):")
            rates = {}
            for style in ("spoken", "letters", "mixed", "unknown"):
                s_all = firsts[firsts["name_style"] == style]
                s_kept = s_all[~s_all["rejected"]]
                if len(s_all) > 0:
                    r_rate = 100.0 * (len(s_all) - len(s_kept)) / len(s_all)
                    rates[style] = r_rate
                    mean_sim = s_all["header_char_sim"].dropna().mean()
                    sim_str = f"{mean_sim:.3f}" if not np.isnan(mean_sim) else "n/a"
                    lines.append(f"  - `{style}`: {len(s_all)} -> {len(s_kept)} (rejected {r_rate:.1f}%, mean header sim={sim_str})")
            base_rate = rates.get("spoken", 0.0)
            for hs in ("letters", "mixed"):
                if hs in rates and rates[hs] > base_rate + 5.0:
                    w = f"WARNING ({title}): `{hs}` rejected at {rates[hs]:.1f}% vs `spoken` {base_rate:.1f}%"
                    lines.append(f"  - **{w}**")
                    print(f"[WARN] {w}")
        lines.append("")

    lit_cmd_df = df_all[df_all["has_literal_cmd_text"] == True]  # noqa: E712
    lines.append("## Inconsistent Labeling Check (Literal 'period' or 'comma' in Transcript)")
    lines.append(f"- Count: **{len(lit_cmd_df)}**")
    for s in lit_cmd_df["stem"].tolist()[:100]:
        lines.append(f"  - `{s}`")

    txt = "\n".join(lines)
    (out_dir / "qc_report.md").write_text(txt, encoding="utf-8")
    return txt


def export_review_samples(df_all: pd.DataFrame, out_dir: Path) -> None:
    rev_root = out_dir / "review_samples"
    if rev_root.exists():
        shutil.rmtree(rev_root, ignore_errors=True)
    rev_root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(CONFIG["random_seed"])
    by_flag: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in df_all.to_dict("records"):
        for flg in (row["flags"] or "").split(";"):
            if flg:
                by_flag[flg].append(row)
    for flg, items in by_flag.items():
        fdir = rev_root / re.sub(r"[^A-Za-z0-9_.-]+", "_", flg)
        fdir.mkdir(parents=True, exist_ok=True)
        for item in rng.sample(items, min(CONFIG["review_samples_per_flag"], len(items))):
            for key in ("audio_path", "text_path"):
                p = Path(item[key]) if item[key] else None
                if p and p.exists():
                    shutil.copy2(p, fdir / p.name)


# =============================================================================
# CLI & MAIN
# =============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="QC pipeline for split Whisper fine-tuning datasets.")
    p.add_argument("--audio_dir", required=True, type=Path)
    p.add_argument("--text_dir", required=True, type=Path)
    p.add_argument("--out_dir", required=True, type=Path)
    p.add_argument("--lang", default="en")
    p.add_argument("--whisper_model", default="medium")
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
    p.add_argument("--abbrev_map", type=Path, default=Path("abbrev_map.json"))
    p.add_argument("--apply", action="store_true")
    p.add_argument("--hard_delete", action="store_true")
    p.add_argument("--min_duration", type=float, default=CONFIG["min_duration_sec"])
    p.add_argument("--max_duration", type=float, default=CONFIG["max_duration_sec"])
    p.add_argument("--min_speech_ratio", type=float, default=CONFIG["min_speech_ratio"])
    p.add_argument("--min_rms_dbfs", type=float, default=CONFIG["min_rms_dbfs"])
    p.add_argument("--max_tokens", type=int, default=CONFIG["max_whisper_tokens"])
    p.add_argument("--severe_clip_ratio", type=float, default=CONFIG["severe_clip_ratio"])
    p.add_argument("--flag_wer", type=float, default=CONFIG["flag_wer_threshold"])
    p.add_argument("--min_wps", type=float, default=CONFIG["default_min_wps"])
    p.add_argument("--max_wps", type=float, default=CONFIG["default_max_wps"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.hard_delete and not args.apply:
        raise SystemExit("ERROR: --hard_delete requires --apply.")
    if args.hard_delete:
        if input("WARNING: --hard_delete will PERMANENTLY delete rejected pairs. Type 'DELETE' to confirm: ").strip() != "DELETE":
            raise SystemExit("Aborted.")

    CONFIG["min_duration_sec"] = args.min_duration
    CONFIG["max_duration_sec"] = args.max_duration
    CONFIG["min_speech_ratio"] = args.min_speech_ratio
    CONFIG["min_rms_dbfs"] = args.min_rms_dbfs
    CONFIG["max_whisper_tokens"] = args.max_tokens
    CONFIG["severe_clip_ratio"] = args.severe_clip_ratio
    CONFIG["flag_wer_threshold"] = args.flag_wer
    CONFIG["default_min_wps"] = args.min_wps
    CONFIG["default_max_wps"] = args.max_wps

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / "asr_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=str(args.out_dir / "qc.log"), level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    abbrev_map = load_abbrev_map(args.abbrev_map)
    pairs, orphans = pair_files(args.audio_dir, args.text_dir)
    print(f"Found {len(pairs)} pairs and {len(orphans)} orphans.")

    vad_model = None
    try:
        vad_model = load_silero_vad()
    except Exception as exc:
        logging.warning("Silero-VAD load failed, using adaptive energy fallback: %s", exc)

    asr_model = None
    try:
        asr_model = WhisperModel(args.whisper_model, device=args.device, compute_type="float16" if args.device == "cuda" else "int8")
    except Exception as exc:
        logging.warning("faster-whisper load failed (%s); baseline ASR skipped.", exc)

    tokenizer = None
    try:
        tokenizer = WhisperTokenizerFast.from_pretrained("openai/whisper-medium")
    except Exception as exc:
        logging.warning("WhisperTokenizerFast load failed (%s); using word*1.5 estimate.", exc)

    records: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}

    for o in orphans:
        records.append({
            "stem": o["stem"],
            "doctor": extract_doctor_id(o["stem"], args.audio_dir),
            "audio_path": str(o["audio_path"]) if o["audio_path"] else "",
            "text_path": str(o["text_path"]) if o["text_path"] else "",
            "duration": np.nan, "sample_rate": np.nan, "channels": np.nan,
            "rms_dbfs": np.nan, "peak": np.nan, "clipping_ratio": np.nan,
            "speech_ratio": np.nan, "word_count": np.nan, "char_count": np.nan,
            "whisper_tokens": np.nan, "words_per_sec": np.nan, "audio_md5": "",
            "baseline_text": "", "detected_lang": "",
            "wer": np.nan, "body_wer": np.nan, "cer": np.nan,
            "header_char_sim": np.nan, "n_spoken_periods": np.nan, "n_written_periods": np.nan,
            "is_first_chunk": is_first_chunk(o["stem"]), "name_style": "unknown",
            "has_literal_cmd_text": False, "rejected": True, "reject_reason": o["reason"],
            "duplicate_of": "", "flags": "", "raw_text": "",
        })

    for pair in tqdm(pairs, desc="QC pairs"):
        stem, ap, tp = pair["stem"], pair["audio_path"], pair["text_path"]
        doc, first_flag = extract_doctor_id(stem, args.audio_dir), is_first_chunk(stem)
        rec: dict[str, Any] = {
            "stem": stem, "doctor": doc, "audio_path": str(ap), "text_path": str(tp),
            "duration": np.nan, "sample_rate": np.nan, "channels": np.nan,
            "rms_dbfs": np.nan, "peak": np.nan, "clipping_ratio": np.nan,
            "speech_ratio": np.nan, "word_count": 0, "char_count": 0,
            "whisper_tokens": 0, "words_per_sec": np.nan, "audio_md5": "",
            "baseline_text": "", "detected_lang": "",
            "wer": np.nan, "body_wer": np.nan, "cer": np.nan,
            "header_char_sim": np.nan, "n_spoken_periods": 0, "n_written_periods": 0,
            "is_first_chunk": first_flag, "name_style": "unknown",
            "has_literal_cmd_text": False, "rejected": False, "reject_reason": "",
            "duplicate_of": "", "flags": "", "raw_text": "",
        }

        try:
            if ap.stat().st_size == 0 or tp.stat().st_size == 0:
                raise ValueError("zero_length_file")

            raw_text = read_transcript_file(tp)
            rec["raw_text"] = raw_text
            cleaned_text = clean_kept_text(raw_text)
            rec["char_count"] = len(cleaned_text)
            ref_words = cleaned_text.split()
            rec["word_count"] = len(ref_words)
            rec["has_literal_cmd_text"] = bool(LITERAL_CMD_RE.search(cleaned_text))
            rec["whisper_tokens"] = len(tokenizer.encode(cleaned_text)) if tokenizer else int(math.ceil(len(ref_words) * 1.5))

            mono, orig_sr, orig_ch, dur = decode_audio(ap, CONFIG["target_sr"])
            if len(mono) == 0 or dur <= 0:
                raise ValueError("empty_decoded_audio")
            rec["duration"], rec["sample_rate"], rec["channels"] = round(dur, 4), orig_sr, orig_ch

            rms = float(np.sqrt(np.mean(mono ** 2) + 1e-12))
            rms_dbfs = 20.0 * math.log10(max(rms, 1e-9))
            peak = float(np.max(np.abs(mono)))
            clip_ratio = float(np.mean(np.abs(mono) >= CONFIG["clip_amplitude_threshold"]))
            speech_ratio = compute_speech_ratio(mono, CONFIG["target_sr"], vad_model)
            speech_dur = max(speech_ratio * dur, 1e-6)

            pcm16_bytes = (np.clip(mono, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
            audio_md5 = hashlib.md5(pcm16_bytes).hexdigest()
            rec["rms_dbfs"], rec["peak"], rec["clipping_ratio"] = round(rms_dbfs, 2), round(peak, 4), round(clip_ratio, 5)
            rec["speech_ratio"], rec["audio_md5"] = round(speech_ratio, 4), audio_md5

            base_text, det_lang, base_words_ts = transcribe_cached(mono, audio_md5, cache_dir, asr_model, args.lang)
            rec["baseline_text"], rec["detected_lang"] = base_text, det_lang

            # Spoken-form normalization for baseline words/sec
            base_collapsed, _ = collapse_spelled_runs(strip_dictation_commands(base_text))
            base_word_cnt = len(base_collapsed.split()) if base_text else len(ref_words)
            wps = base_word_cnt / speech_dur
            rec["words_per_sec"] = round(wps, 3)

            ref_norm = normalize_for_wer(cleaned_text, abbrev_map, collapse_spelling=False)
            hyp_norm = normalize_for_wer(base_text, abbrev_map, collapse_spelling=True)
            wer_val = jiwer_wer(ref_norm, hyp_norm) if ref_norm else (0.0 if not hyp_norm else 1.0)
            cer_val = jiwer_cer(ref_norm, hyp_norm) if ref_norm else (0.0 if not hyp_norm else 1.0)
            rec["wer"], rec["cer"] = round(float(wer_val), 4), round(float(cer_val), 4)

            n_spk, n_wrt, punct_mismatch = punctuation_consistency(base_text, cleaned_text)
            rec["n_spoken_periods"], rec["n_written_periods"] = n_spk, n_wrt

            flags: list[str] = []
            if punct_mismatch and asr_model is not None:
                flags.append("punctuation_mismatch")

            if first_flag:
                rec["name_style"] = classify_name_style_from_baseline(base_text, True)
                ref_name = extract_ref_name_before_date(cleaned_text)
                _, ref_body, has_date = split_header_and_body(cleaned_text)
                date_m = DATE_RE.search(base_text)
                if ref_name and base_text:
                    hyp_hdr = base_text[: date_m.start()] if date_m else " ".join(base_text.split()[: max(len(ref_name.split()) + 4, 6)])
                    rec["header_char_sim"] = round(header_char_similarity(ref_name, hyp_hdr), 4)
                if has_date and ref_body:
                    body_ref_norm = normalize_for_wer(ref_body, abbrev_map, collapse_spelling=False)
                    if date_m:
                        body_hyp_norm = normalize_for_wer(base_text[date_m.end():], abbrev_map, collapse_spelling=True)
                    else:
                        # Estimate N seconds of header from word timestamps using ref header word count
                        est_n_words = max(len(ref_name.split()) + 2, 3)
                        if len(base_words_ts) > est_n_words:
                            cutoff_t = base_words_ts[est_n_words - 1]["end"]
                            kept_ws = [w["word"] for w in base_words_ts if w["start"] > cutoff_t]
                            body_hyp_norm = normalize_for_wer(" ".join(kept_ws), abbrev_map, collapse_spelling=True)
                        else:
                            body_hyp_norm = hyp_norm
                    if body_ref_norm:
                        rec["body_wer"] = round(float(jiwer_wer(body_ref_norm, body_hyp_norm)), 4)

            hallucinated = is_hallucination(base_text) if asr_model is not None else False

            # ---------------- REJECT RULES ----------------
            if dur < CONFIG["min_duration_sec"]:
                rec["rejected"], rec["reject_reason"] = True, "duration_too_short"
            elif dur > CONFIG["max_duration_sec"]:
                rec["rejected"], rec["reject_reason"] = True, "duration_too_long"
            elif speech_ratio < CONFIG["min_speech_ratio"]:
                rec["rejected"], rec["reject_reason"] = True, "low_speech_ratio"
            elif rms_dbfs < CONFIG["min_rms_dbfs"]:
                rec["rejected"], rec["reject_reason"] = True, "low_rms_dbfs"
            elif hallucinated and speech_ratio < CONFIG["hallucination_speech_ratio"]:
                rec["rejected"], rec["reject_reason"] = True, "hallucinated_low_speech"
            elif len(ref_words) == 0:
                rec["rejected"], rec["reject_reason"] = True, "empty_transcript"
            elif dur > CONFIG["long_audio_word_check_sec"] and len(ref_words) < CONFIG["min_words_long_audio"]:
                rec["rejected"], rec["reject_reason"] = True, "too_few_words"
            elif rec["whisper_tokens"] > CONFIG["max_whisper_tokens"]:
                rec["rejected"], rec["reject_reason"] = True, "token_limit_exceeded"
            elif audio_md5 in seen_hashes:
                rec["rejected"], rec["reject_reason"], rec["duplicate_of"] = True, "duplicate_audio", seen_hashes[audio_md5]
            elif clip_ratio > CONFIG["severe_clip_ratio"]:
                rec["rejected"], rec["reject_reason"] = True, "severe_clipping"

            if audio_md5 not in seen_hashes and not rec["rejected"]:
                seen_hashes[audio_md5] = stem

            # ---------------- FLAG RULES (non-destructive) ----------------
            wer_check = rec["body_wer"] if (first_flag and not np.isnan(rec["body_wer"])) else rec["wer"]
            if not np.isnan(wer_check) and wer_check > CONFIG["flag_wer_threshold"]:
                flags.append("high_wer")
            if first_flag and not np.isnan(rec["header_char_sim"]) and rec["header_char_sim"] < CONFIG["flag_header_sim_threshold"]:
                if not np.isnan(rec["body_wer"]) and rec["body_wer"] > CONFIG["flag_wer_threshold"]:
                    flags.append("low_header_and_body_match")
            if det_lang and det_lang != args.lang:
                flags.append("language_mismatch")
            if CONFIG["flag_clip_ratio_low"] <= clip_ratio <= CONFIG["severe_clip_ratio"]:
                flags.append("moderate_clipping")
            has_date_ref = bool(DATE_RE.search(cleaned_text))
            if first_flag and not has_date_ref:
                flags.append("first_chunk_missing_date")
            if has_unusual_chars(raw_text):
                flags.append("unusual_chars")
            rec["flags"] = ";".join(flags)

        except Exception as exc:
            logging.error("Failed on %s: %s\n%s", stem, exc, traceback.format_exc())
            rec["rejected"] = True
            rec["reject_reason"] = f"error: {type(exc).__name__}: {exc}"

        records.append(rec)

    df = pd.DataFrame(records)

    # Per-doctor 5th-95th WPS range (fallback to default 1.0-4.0) + 1st/99th percentile outliers
    for doc, grp in df[~df["rejected"]].groupby("doctor"):
        wps_vals = grp["words_per_sec"].dropna()
        if len(wps_vals) >= 10:
            wps_lo = float(np.percentile(wps_vals, CONFIG["wps_low_pct"]))
            wps_hi = float(np.percentile(wps_vals, CONFIG["wps_high_pct"]))
        else:
            wps_lo, wps_hi = CONFIG["default_min_wps"], CONFIG["default_max_wps"]

        wps_mask = (df["doctor"] == doc) & (~df["rejected"]) & ((df["words_per_sec"] < wps_lo) | (df["words_per_sec"] > wps_hi))
        for idx in df[wps_mask].index:
            df.at[idx, "flags"] = f"{df.at[idx, 'flags']};wps_out_of_range".strip(";")

        if len(grp) >= 10:
            vals = grp["duration"].dropna()
            if not vals.empty:
                lo, hi = np.percentile(vals, CONFIG["outlier_low_pct"]), np.percentile(vals, CONFIG["outlier_high_pct"])
                mask = (df["doctor"] == doc) & (~df["rejected"]) & ((df["duration"] < lo) | (df["duration"] > hi))
                for idx in df[mask].index:
                    df.at[idx, "flags"] = f"{df.at[idx, 'flags']};duration_outlier_pct".strip(";")

    # Write CSVs BEFORE touching any files
    df.drop(columns=["raw_text"]).to_csv(args.out_dir / "qc_metrics.csv", index=False, encoding="utf-8")
    df_rej = df[df["rejected"]].copy()
    df_rej.drop(columns=["raw_text"]).to_csv(args.out_dir / "rejected.csv", index=False, encoding="utf-8")
    df[df["flags"] != ""].drop(columns=["raw_text"]).to_csv(args.out_dir / "flagged.csv", index=False, encoding="utf-8")

    export_review_samples(df, args.out_dir)
    save_histograms(df, args.out_dir)
    build_report(df, args.out_dir, args.apply)

    if not args.apply:
        print(f"\n[DRY RUN] Would reject {len(df_rej)} item(s). See {args.out_dir / 'rejected.csv'}.")
        return

    quarantine_records = []
    for _, row in df_rej.iterrows():
        ap = Path(row["audio_path"]) if row["audio_path"] else None
        tp = Path(row["text_path"]) if row["text_path"] else None
        reason_dir = re.sub(r"[^A-Za-z0-9_.-]+", "_", row["reject_reason"])[:80]
        if args.hard_delete:
            atomic_delete_pair(ap, tp)
        else:
            ma, mt = atomic_move_pair(ap, tp, args.out_dir / "quarantine" / reason_dir)
            quarantine_records.append({
                "orig_audio": str(ap) if ap else "",
                "orig_text": str(tp) if tp else "",
                "quar_audio": str(ma) if ma else "",
                "quar_text": str(mt) if mt else "",
                "reason": row["reject_reason"],
            })

    if quarantine_records:
        (args.out_dir / "quarantine_manifest.json").write_text(json.dumps(quarantine_records, indent=2), encoding="utf-8")

    backup_dir = args.out_dir / "text_backup"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for _, row in df[~df["rejected"]].iterrows():
        tp = Path(row["text_path"])
        if tp.suffix.lower() == ".txt" and tp.exists():
            orig = row["raw_text"]
            fixed = clean_kept_text(orig)
            if fixed != orig.strip():
                shutil.copy2(tp, backup_dir / tp.name)
                tp.write_text(fixed + "\n", encoding="utf-8", newline="\n")

    n_pairs, orph_a, orph_t = verify_one_to_one(args.audio_dir, args.text_dir)
    print(f"\nPost-run verification: {n_pairs} matched pairs | orphan_audio={len(orph_a)} | orphan_text={len(orph_t)}")
    if orph_a or orph_t:
        print(f"[ERROR] Mismatches remain! orphan_audio={orph_a[:5]} orphan_text={orph_t[:5]}")


if __name__ == "__main__":
    main()
