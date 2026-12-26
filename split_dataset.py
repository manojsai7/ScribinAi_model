"""
split_dataset.py: Fast, low-RAM audio + transcript splitter for Whisper-compatible datasets.

Uses Silero VAD + faster-whisper (tiny.en INT8) word-level timestamps anchored via
SequenceMatcher onto formatted clinical transcripts, keeping CPU RAM low (<700 MB) and
processing ~10x faster than Wav2Vec2 on CPU.

Outputs (no train/val/test split folders; default prefix: Applebaum_nov_2026):
    Applebaum_nov_2026_split_audio/<file_id>_seg_0000.wav       (16 kHz, 1-ch mono, PCM_16, <= 28 s)
    Applebaum_nov_2026_split_transcripts/<file_id>_seg_0000.txt (clean, filler-free text)
    Applebaum_nov_2026_manifest.csv       (audio_file, transcript_file, transcription, duration, source_file)
    Applebaum_nov_2026_skipped.csv        (audit log of dropped clips/files with reasons)

Usage:
    python split_dataset.py
    python split_dataset.py --prefix Applebaum_nov_2026
    python split_dataset.py --limit 5          # test on first 5 files
    python split_dataset.py --keep-fillers     # keep um/uh/er/eh
    python split_dataset.py --keep-blanks      # keep chunks containing ___ blanks
    python split_dataset.py --keep-footer      # append unspoken boilerplate footer to last chunk
"""
import argparse
import ctypes
import difflib
import gc
import os
import re
import shutil
import subprocess
from collections import Counter
from ctypes import wintypes

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from silero_vad import get_speech_timestamps, load_silero_vad

# ----------------------------- config ---------------------------------------
DEFAULT_PREFIX = "Applebaum_nov_2026"
RAW_AUDIO_DIR = f"{DEFAULT_PREFIX}_raw_audio"
RAW_TEXT_DIR = f"{DEFAULT_PREFIX}_raw_transcripts"
INPUT_CSV = f"{DEFAULT_PREFIX}_raw_transcripts.csv"

OUT_AUDIO_DIR = f"{DEFAULT_PREFIX}_split_audio"
OUT_TEXT_DIR = f"{DEFAULT_PREFIX}_split_transcripts"
MANIFEST_CSV = f"{DEFAULT_PREFIX}_manifest.csv"
SKIPPED_CSV = f"{DEFAULT_PREFIX}_skipped.csv"

TARGET_SR = 16000
ASR_MODEL_SIZE = "tiny.en"

MIN_DUR = 1.0
MAX_CHUNK_DUR = 24.0          # target max span before cutting at sentence/paragraph boundary
MAX_DIRECT_DUR = 28.0         # hard max clip length (Whisper encoder window = 30 s)
MIN_TAIL_DUR = 1.5
PAD_SEC = 0.10
MIN_RMS = 1e-4
MIN_SPEECH_RATIO = 0.25
MIN_CPS, MAX_CPS = 1.0, 25.0

FOOTER_LINE_RE = re.compile(
    r"^(?:(?:[A-Z]{2,5})?/pmt(?:\s+dictated\s+but\s+not\s+proof\s*read\.?)?|dictated\s+but\s+not\s+proof\s*read\.?)$",
    re.IGNORECASE,
)
UNSURE_TAG_RE = re.compile(r"</?UNSURE>", re.IGNORECASE)
UNIN_TAG_RE = re.compile(r"<(?:UNIN|INAUDIBLE_SPEECH)\s*/?>", re.IGNORECASE)
BLANK_MARKER_RE = re.compile(r"_{2,}(?:\s*\d{1,2}:\d{2})?")
FILLER_RE = re.compile(r"(?:^|\s)\b(?:um+|uh+|er+|eh+)\b[,.]?(?=\s|$)", re.IGNORECASE)
MULTI_PUNCT_RE = re.compile(r"\s+([,.?!])")
DUP_COMMA_RE = re.compile(r",\s*,+")
LEADING_PUNCT_RE = re.compile(r"^[\s,.;:]+")
TRAILING_COMMA_RE = re.compile(r",\s*$")
UNIN_SENTINEL = "__UNIN__"
AUDIO_EXTS = (".m4a", ".wav", ".mp3", ".flac", ".ogg", ".dss")

_ONES = ["ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE",
         "TEN", "ELEVEN", "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN", "SIXTEEN",
         "SEVENTEEN", "EIGHTEEN", "NINETEEN"]
_TENS = ["", "", "TWENTY", "THIRTY", "FORTY", "FIFTY", "SIXTY", "SEVENTY", "EIGHTY", "NINETY"]


def int_to_words(n):
    if n < 20:
        return [_ONES[n]]
    if n < 100:
        return [_TENS[n // 10]] + ([_ONES[n % 10]] if n % 10 else [])
    if n < 1000:
        rem = n % 100
        return [_ONES[n // 100], "HUNDRED"] + (int_to_words(rem) if rem else [])
    if n < 10000:
        rem = n % 1000
        return [_ONES[n // 1000], "THOUSAND"] + (int_to_words(rem) if rem else [])
    return [_ONES[int(d)] for d in str(n)]


def expand_token_for_align(tok):
    """Expand numbers/dates/decimals into spoken lowercase words ONLY for ASR anchor matching."""
    tok = tok.replace("&", " and ")
    core = re.sub(r"[^\w./:\s-]", "", tok)
    if not core:
        return ""
    parts = re.split(r"([/:.-])", core)
    out = []
    for p in parts:
        if not p:
            continue
        if p == ".":
            if out and out[-1] in _ONES + _TENS + ["HUNDRED", "THOUSAND"]:
                out.append("POINT")
            continue
        if p in ("/", ":", "-"):
            continue
        if p.isdigit():
            val = int(p)
            if len(p) > 1 and p.startswith("0"):
                out.extend(_ONES[int(d)] for d in p)
            else:
                out.extend(int_to_words(val))
        else:
            sub = re.findall(r"\d+|[A-Za-z']+", p)
            for s in sub:
                if s.isdigit():
                    out.extend(int_to_words(int(s)))
                else:
                    out.append(s.upper())
    return " ".join(out).lower()


def get_rss_mb():
    try:
        class MEM(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("pf", wintypes.DWORD),
                ("peak", ctypes.c_size_t), ("ws", ctypes.c_size_t),
                ("qpp", ctypes.c_size_t), ("pp", ctypes.c_size_t),
                ("qnp", ctypes.c_size_t), ("np", ctypes.c_size_t),
                ("pfu", ctypes.c_size_t), ("ppfu", ctypes.c_size_t),
            ]
        m = MEM()
        m.cb = ctypes.sizeof(m)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi")
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(MEM), wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(m), m.cb):
            return 0, 0
        return m.ws // 1048576, m.peak // 1048576
    except Exception:
        return 0, 0


# ----------------------------- text helpers ---------------------------------
def split_footer_lines(multiline_text):
    lines = [ln.strip() for ln in str(multiline_text).splitlines() if ln.strip()]
    body_lines, footer_lines = [], []
    for ln in lines:
        if FOOTER_LINE_RE.match(ln):
            footer_lines.append(ln)
        else:
            body_lines.append(ln)
    return body_lines, " ".join(footer_lines)


def clean_transcript(s, strip_fillers=True):
    s = UNSURE_TAG_RE.sub("", str(s))
    s = UNIN_TAG_RE.sub(" ", s)
    if strip_fillers:
        s = FILLER_RE.sub(" ", s)
        s = DUP_COMMA_RE.sub(",", s)
        s = MULTI_PUNCT_RE.sub(r"\1", s)
        s = LEADING_PUNCT_RE.sub("", s)
        s = TRAILING_COMMA_RE.sub("", s)
    return " ".join(s.split())


def parse_body_words(body_lines):
    words, flags, para_ends = [], [], []
    has_marker = False
    for line in body_lines:
        clean_line = UNSURE_TAG_RE.sub("", line)
        if UNIN_TAG_RE.search(clean_line) or BLANK_MARKER_RE.search(clean_line):
            has_marker = True
        marked = UNIN_TAG_RE.sub(f" {UNIN_SENTINEL} ", clean_line)
        marked = BLANK_MARKER_RE.sub(f" {UNIN_SENTINEL} ", marked)
        toks = marked.split()
        pending = False
        line_word_count = 0
        for tok in toks:
            if tok == UNIN_SENTINEL:
                pending = True
                if flags:
                    flags[-1] = True
                continue
            words.append(tok)
            flags.append(pending)
            para_ends.append(False)
            pending = False
            line_word_count += 1
        if line_word_count > 0:
            para_ends[-1] = True
    return words, flags, para_ends, has_marker


# ----------------------------- audio loading --------------------------------
def load_audio_16k_mono(path):
    """Decode any audio (.m4a, .wav, .mp3, ...) into writable float32 16 kHz mono."""
    try:
        info = sf.info(path)
        if info.samplerate == TARGET_SR and info.channels == 1:
            audio, _ = sf.read(path, dtype="float32", always_2d=False)
            return np.array(audio, dtype=np.float32, copy=True)
    except Exception:
        pass

    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(TARGET_SR), "-"]
    )
    return np.frombuffer(raw, dtype=np.float32).copy()


# ----------------------------- chunk/header boundaries ----------------------
_HEADER_KEY_PREFIX_RE = re.compile(
    r"^(?:patient|name|date|dos|dob|visit|mrn|id|account|acct|doctor|physician|provider|age|sex|gender|re)\b",
    re.IGNORECASE,
)
_SINGLE_UPPER_RE = re.compile(r"^[A-Z]\.?$")
_SINGLE_UPPER_NEXT_RE = re.compile(r"^[A-Z][.,;:]?$")


def tag_header_and_atomic_tokens(doc_entries):
    """Mark opening patient-name/metadata header spans and atomic tokens so make_chunks
    never cuts mid-patient-name, mid-header-key-value, or mid-spelled-letter run."""
    if not doc_entries:
        return doc_entries

    paras = []
    cur = []
    for idx, entry in enumerate(doc_entries):
        entry.setdefault("in_header", False)
        entry.setdefault("no_split_after", False)
        entry.setdefault("header_boundary", False)
        cur.append(idx)
        if entry.get("para_end"):
            paras.append(cur)
            cur = []
    if cur:
        paras.append(cur)

    header_para_idxs = set()
    if paras:
        p0 = paras[0]
        # Line 0 is the opening patient name / title line unless transcript lacks line breaks
        if len(p0) <= 12:
            header_para_idxs.add(0)
        for p_idx in range(1, min(4, len(paras))):
            if (p_idx - 1) not in header_para_idxs:
                break
            p_indices = paras[p_idx]
            if len(p_indices) > 10:
                break
            p_texts = [doc_entries[i]["text"] for i in p_indices]
            has_colon_key = any(t.endswith(":") for t in p_texts[:5])
            starts_meta = bool(p_texts and _HEADER_KEY_PREFIX_RE.match(p_texts[0]))
            ends_sentence = bool(p_texts and p_texts[-1][-1] in ".?!" and len(p_texts) > 5)
            if has_colon_key or (starts_meta and not ends_sentence):
                header_para_idxs.add(p_idx)
            else:
                break

    for p_idx in sorted(header_para_idxs):
        p_indices = paras[p_idx]
        for pos, i in enumerate(p_indices):
            doc_entries[i]["in_header"] = True
            if pos < len(p_indices) - 1:
                doc_entries[i]["no_split_after"] = True
        if (p_idx + 1) in header_para_idxs and p_indices:
            doc_entries[p_indices[-1]]["header_boundary"] = True

    # Document-wide atomic protections: colon labels and spelled single uppercase letters (e.g. J O H N)
    for i in range(len(doc_entries)):
        txt = doc_entries[i]["text"]
        if txt.endswith(":") and i < len(doc_entries) - 1:
            doc_entries[i]["no_split_after"] = True
        if (
            i < len(doc_entries) - 1
            and _SINGLE_UPPER_RE.match(txt)
            and _SINGLE_UPPER_NEXT_RE.match(doc_entries[i + 1]["text"])
        ):
            doc_entries[i]["no_split_after"] = True

    return doc_entries


# ----------------------------- anchor alignment -----------------------------
def align_via_asr(audio, body_lines, asr_model, speech_ts):
    """Align transcript words onto audio timeline using faster-whisper word timestamps
    plus SequenceMatcher anchor filtering & smooth linear interpolation."""
    total_dur = len(audio) / TARGET_SR
    segs, _ = asr_model.transcribe(
        audio,
        word_timestamps=True,
        vad_filter=True,
        beam_size=1,
        best_of=1,
        temperature=0.0,
        condition_on_previous_text=False,
    )
    asr_words = []
    for s in segs:
        for w in (s.words or []):
            tok = re.sub(r"[^a-z0-9]", "", w.word.lower())
            if tok:
                asr_words.append((tok, float(w.start), float(w.end)))

    words, flags, para_ends, _ = parse_body_words(body_lines)
    if not words or not asr_words:
        return []

    doc_entries = tag_header_and_atomic_tokens([
        {"text": w, "start": None, "end": None, "has_unin": bool(u), "para_end": bool(pe)}
        for w, u, pe in zip(words, flags, para_ends)
    ])

    doc_flat, doc_map = [], []
    for idx, w in enumerate(words):
        exp = expand_token_for_align(w).split()
        if not exp:
            tok = re.sub(r"[^a-z0-9]", "", w.lower())
            exp = [tok] if tok else []
        for t in exp:
            t_clean = re.sub(r"[^a-z0-9]", "", t)
            if t_clean:
                doc_flat.append(t_clean)
                doc_map.append(idx)

    asr_flat = [x[0] for x in asr_words]
    sm = difflib.SequenceMatcher(None, doc_flat, asr_flat, autojunk=False)

    # First keep strong multi-word anchors (>=2 consecutive matches) to prevent outlier single-word jumps
    strong_blocks = []
    weak_singles = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            if (i2 - i1) >= 2:
                strong_blocks.append((i1, i2, j1, j2))
            elif (i2 - i1) == 1 and len(doc_flat[i1]) >= 4:
                weak_singles.append((i1, i2, j1, j2))

    chosen_blocks = list(strong_blocks)
    for i1, i2, j1, j2 in weak_singles:
        # Accept single-word match only if it sits strictly inside surrounding strong anchors
        prev_j = max((b[3] for b in strong_blocks if b[1] <= i1), default=0)
        next_j = min((b[2] for b in strong_blocks if b[0] >= i2), default=len(asr_flat))
        if prev_j <= j1 < next_j:
            chosen_blocks.append((i1, i2, j1, j2))

    if not chosen_blocks:
        # Fallback: accept any equal matches
        chosen_blocks = [(i1, i2, j1, j2) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag == "equal"]

    for i1, i2, j1, j2 in chosen_blocks:
        for k in range(i2 - i1):
            d_idx = doc_map[i1 + k]
            _, s_t, e_t = asr_words[j1 + k]
            if doc_entries[d_idx]["start"] is None or s_t < doc_entries[d_idx]["start"]:
                doc_entries[d_idx]["start"] = s_t
            if doc_entries[d_idx]["end"] is None or e_t > doc_entries[d_idx]["end"]:
                doc_entries[d_idx]["end"] = e_t

    anchored = [i for i, d in enumerate(doc_entries) if d["start"] is not None]
    if not anchored:
        return []

    speech_start = (speech_ts[0]["start"] / TARGET_SR) if speech_ts else 0.0
    speech_end = (speech_ts[-1]["end"] / TARGET_SR) if speech_ts else total_dur

    # Interpolate leading words from start of actual speech
    first_i = anchored[0]
    if first_i > 0:
        t0 = min(speech_start, doc_entries[first_i]["start"])
        t1 = doc_entries[first_i]["start"]
        step = max(0.0, t1 - t0) / first_i
        for i in range(first_i):
            doc_entries[i]["start"] = round(t0 + i * step, 3)
            doc_entries[i]["end"] = round(t0 + (i + 1) * step, 3)

    # Interpolate interior gaps
    for a, b in zip(anchored, anchored[1:]):
        if b - a > 1:
            t0 = doc_entries[a]["end"]
            t1 = max(t0, doc_entries[b]["start"])
            step = (t1 - t0) / (b - a - 1)
            for k, i in enumerate(range(a + 1, b)):
                doc_entries[i]["start"] = round(t0 + k * step, 3)
                doc_entries[i]["end"] = round(t0 + (k + 1) * step, 3)

    # Interpolate trailing words to end of actual speech
    last_i = anchored[-1]
    rem = len(doc_entries) - 1 - last_i
    if rem > 0:
        t0 = doc_entries[last_i]["end"]
        t1 = max(t0, speech_end)
        step = (t1 - t0) / rem
        for k, i in enumerate(range(last_i + 1, len(doc_entries))):
            doc_entries[i]["start"] = round(t0 + k * step, 3)
            doc_entries[i]["end"] = round(t0 + (k + 1) * step, 3)

    # Ensure leading/trailing speech boundaries are seen by make_chunks BEFORE chunking
    doc_entries[0]["start"] = min(doc_entries[0]["start"], speech_start)
    doc_entries[0]["end"] = max(doc_entries[0]["end"], doc_entries[0]["start"])
    doc_entries[-1]["end"] = max(doc_entries[-1]["end"], speech_end)
    doc_entries[-1]["start"] = min(doc_entries[-1]["start"], doc_entries[-1]["end"])

    return doc_entries


# ----------------------------- chunking & checks ----------------------------
def _score_split_boundary(window, cur, k):
    gap = max(0.0, cur[k + 1]["start"] - window[k]["end"])
    last_ch = window[k]["text"][-1]
    sent_bonus = 3.0 if last_ch in ".?!" else (-2.0 if last_ch == ":" else 0.0)
    para_bonus = 4.0 if window[k].get("para_end") else 0.0
    hdr_penalty = -25.0 if window[k].get("header_boundary") else 0.0
    return gap + sent_bonus + para_bonus + hdr_penalty


def make_chunks(words):
    chunks, cur = [], []
    for w in words:
        cur.append(w)
        while cur[-1]["end"] - cur[0]["start"] > MAX_CHUNK_DUR and len(cur) > 1:
            window = cur[:-1]
            lo = cur[0]["start"] + 0.50 * MAX_CHUNK_DUR
            best, best_score = None, -1e9
            for k in range(len(window)):
                if window[k]["end"] < lo or window[k].get("no_split_after"):
                    continue
                score = _score_split_boundary(window, cur, k)
                if score > best_score:
                    best, best_score = k, score
            if best is None:
                # Avoid cutting inside an opening patient name / header / spelled-letter run
                for k in range(len(window) - 1, -1, -1):
                    if window[k].get("no_split_after"):
                        continue
                    pos_bias = 0.05 * ((window[k]["end"] - cur[0]["start"]) / MAX_CHUNK_DUR)
                    score = _score_split_boundary(window, cur, k) + pos_bias
                    if score > best_score:
                        best, best_score = k, score
            if best is None:
                best = len(window) - 1
            chunks.append(cur[:best + 1])
            cur = cur[best + 1:]
    if cur:
        chunks.append(cur)

    if len(chunks) >= 2:
        tail, prev = chunks[-1], chunks[-2]
        tail_dur = tail[-1]["end"] - tail[0]["start"]
        merged_dur = tail[-1]["end"] - prev[0]["start"]
        if tail_dur < MIN_TAIL_DUR and merged_dur <= MAX_DIRECT_DUR - 2 * PAD_SEC:
            chunks[-2] = prev + tail
            chunks.pop()
    return chunks


def clip_bounds(chunks, idx, total_dur):
    ch = chunks[idx]
    s, e = ch[0]["start"], ch[-1]["end"]
    lo = 0.0 if idx == 0 else (chunks[idx - 1][-1]["end"] + s) / 2
    hi = total_dur if idx == len(chunks) - 1 else (e + chunks[idx + 1][0]["start"]) / 2
    p_start = min(s, max(lo, s - PAD_SEC))
    p_end = max(e, min(hi, e + PAD_SEC))
    return max(0.0, p_start), min(total_dur, p_end)


def speech_ratio_from_ts(speech_ts, s_sample, e_sample):
    total = max(e_sample - s_sample, 1)
    overlap = 0
    for t in speech_ts:
        ov = min(e_sample, int(t["end"])) - max(s_sample, int(t["start"]))
        if ov > 0:
            overlap += ov
    return overlap / total


def check_clip(clip, text, dur, speech_ts, s_sample, e_sample, has_unin=False, drop_unin=True):
    if not text:
        return "empty_after_cleaning"
    if drop_unin and has_unin:
        return "contains_blank_or_unin"
    if dur < MIN_DUR:
        return "too_short"
    if dur > MAX_DIRECT_DUR:
        return "too_long"
    if float(np.sqrt(np.mean(clip ** 2))) < MIN_RMS:
        return "digital_silence"
    cps = len(text) / dur
    if cps < MIN_CPS or cps > MAX_CPS:
        return "label_cps_out_of_range"
    if speech_ratio_from_ts(speech_ts, s_sample, e_sample) < MIN_SPEECH_RATIO:
        return "mostly_silence_vad"
    return None


def load_input_rows():
    if os.path.exists(INPUT_CSV):
        df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        missing = {"filename", "transcription"} - set(df.columns)
        if missing:
            raise RuntimeError(f"{INPUT_CSV} is missing columns: {missing}")
        return df.drop_duplicates(subset=["filename"], keep="first").reset_index(drop=True)

    if not os.path.isdir(RAW_AUDIO_DIR) or not os.path.isdir(RAW_TEXT_DIR):
        raise RuntimeError(f"Neither {INPUT_CSV} nor ({RAW_AUDIO_DIR}/ + {RAW_TEXT_DIR}/) found.")
    rows = []
    for audio_file in sorted(os.listdir(RAW_AUDIO_DIR)):
        if not audio_file.lower().endswith(AUDIO_EXTS):
            continue
        txt_path = os.path.join(RAW_TEXT_DIR, os.path.splitext(audio_file)[0] + ".txt")
        if os.path.exists(txt_path):
            with open(txt_path, "r", encoding="utf-8-sig") as fh:
                txt_body = fh.read()
            rows.append({
                "filename": audio_file,
                "txt_file": f"{RAW_TEXT_DIR}/{os.path.basename(txt_path)}",
                "transcription": " ".join(txt_body.split()),
            })
    return pd.DataFrame(rows)


def read_multiline_for_row(row):
    txt_rel = row.get("txt_file", "").strip()
    if txt_rel and os.path.exists(txt_rel):
        with open(txt_rel, "r", encoding="utf-8-sig") as fh:
            return fh.read()
    stem = os.path.splitext(row["filename"].strip())[0]
    fallback = os.path.join(RAW_TEXT_DIR, f"{stem}.txt")
    if os.path.exists(fallback):
        with open(fallback, "r", encoding="utf-8-sig") as fh:
            return fh.read()
    return row["transcription"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prefix", default=DEFAULT_PREFIX, help="Folder prefix (default: Applebaum_nov_2026)")
    p.add_argument("--limit", type=int, default=0, help="Only process first N recordings")
    p.add_argument("--keep-fillers", action="store_true", help="Keep um/uh/er/eh instead of stripping")
    p.add_argument("--keep-blanks", action="store_true", help="Keep chunks adjacent to ___ / <UNIN/> markers")
    p.add_argument("--keep-footer", action="store_true", help="Append boilerplate footer to the last chunk")
    return p.parse_args()


def main():
    global RAW_AUDIO_DIR, RAW_TEXT_DIR, INPUT_CSV, OUT_AUDIO_DIR, OUT_TEXT_DIR, MANIFEST_CSV, SKIPPED_CSV
    args = parse_args()
    prefix = args.prefix.rstrip("_")
    RAW_AUDIO_DIR = f"{prefix}_raw_audio"
    RAW_TEXT_DIR = f"{prefix}_raw_transcripts"
    INPUT_CSV = f"{prefix}_raw_transcripts.csv"
    OUT_AUDIO_DIR = f"{prefix}_split_audio"
    OUT_TEXT_DIR = f"{prefix}_split_transcripts"
    MANIFEST_CSV = f"{prefix}_manifest.csv"
    SKIPPED_CSV = f"{prefix}_skipped.csv"
    strip_fillers = not args.keep_fillers
    drop_unin = not args.keep_blanks

    df_raw = load_input_rows()
    if args.limit:
        df_raw = df_raw.head(args.limit)
    if df_raw.empty:
        raise RuntimeError("No input recordings found.")

    shutil.rmtree(OUT_AUDIO_DIR, ignore_errors=True)
    shutil.rmtree(OUT_TEXT_DIR, ignore_errors=True)
    for f in (MANIFEST_CSV, SKIPPED_CSV):
        if os.path.exists(f):
            os.remove(f)
    os.makedirs(OUT_AUDIO_DIR, exist_ok=True)
    os.makedirs(OUT_TEXT_DIR, exist_ok=True)

    vad_model = load_silero_vad()
    asr_model = WhisperModel(ASR_MODEL_SIZE, device="cpu", compute_type="int8")

    rows, skipped = [], []
    stats = Counter()
    used_stems = set()

    def skip(name, reason):
        skipped.append({"filename": name, "reason": reason})
        stats[reason] += 1

    def save_pair(out_stem, clip, text, dur, source_file):
        wav_name = f"{out_stem}.wav"
        txt_name = f"{out_stem}.txt"
        wav_rel = f"{OUT_AUDIO_DIR}/{wav_name}"
        txt_rel = f"{OUT_TEXT_DIR}/{txt_name}"
        sf.write(os.path.join(OUT_AUDIO_DIR, wav_name), clip, TARGET_SR, subtype="PCM_16")
        with open(os.path.join(OUT_TEXT_DIR, txt_name), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text + "\n")
        rows.append({
            "audio_file": wav_rel,
            "transcript_file": txt_rel,
            "transcription": text,
            "duration": round(dur, 2),
            "source_file": source_file,
        })

    for i, row in df_raw.iterrows():
        filename = row["filename"].strip()
        audio_path = os.path.join(RAW_AUDIO_DIR, filename)
        if not os.path.exists(audio_path):
            skip(filename, "audio_not_found")
            continue

        multiline_txt = read_multiline_for_row(row)
        body_lines, footer_text = split_footer_lines(multiline_txt)
        words, flags, para_ends, has_marker = parse_body_words(body_lines)
        if not words:
            skip(filename, "empty_transcription")
            continue

        stem, ext = os.path.splitext(filename)
        stem = stem.replace("/", "_").replace("\\", "_").strip("_")
        if stem in used_stems:
            base_stem = f"{stem}_{ext.lstrip('.')}" if ext else stem
            cand, c = base_stem, 2
            while cand in used_stems:
                cand = f"{base_stem}_{c}"
                c += 1
            stem = cand
        used_stems.add(stem)

        try:
            audio = load_audio_16k_mono(audio_path)
        except Exception as exc:
            print(f"[warn] failed to load {filename}: {exc}", flush=True)
            skip(filename, "load_failed")
            continue

        total_dur = len(audio) / TARGET_SR
        if total_dur < MIN_DUR:
            skip(filename, "too_short")
            del audio
            continue

        speech_ts = get_speech_timestamps(torch.from_numpy(audio), vad_model, sampling_rate=TARGET_SR)

        # Short clip: already <= 28s, no splitting needed
        if total_dur <= MAX_DIRECT_DUR:
            raw_body = " ".join(body_lines)
            if args.keep_footer and footer_text:
                raw_body = f"{raw_body} {footer_text}".strip()
            text = clean_transcript(raw_body, strip_fillers=strip_fillers)
            reason = check_clip(audio, text, total_dur, speech_ts, 0, len(audio),
                                has_unin=has_marker, drop_unin=drop_unin)
            if reason:
                skip(filename, reason)
            else:
                save_pair(stem, audio, text, total_dur, filename)
            del audio
            gc.collect()
            continue

        # Long recording (> 28s): ASR anchor alignment + clean sentence/paragraph slicing
        try:
            aligned_words = align_via_asr(audio, body_lines, asr_model, speech_ts)
        except Exception as exc:
            print(f"[warn] alignment failed for {filename}: {exc}", flush=True)
            skip(filename, "alignment_failed")
            del audio
            gc.collect()
            continue

        if not aligned_words:
            skip(filename, "no_word_timestamps")
            del audio
            gc.collect()
            continue

        chunks = make_chunks(aligned_words)
        kept_here = 0
        for idx, ch in enumerate(chunks):
            p_start, p_end = clip_bounds(chunks, idx, total_dur)
            dur = p_end - p_start
            s_smp, e_smp = int(p_start * TARGET_SR), int(p_end * TARGET_SR)
            clip = audio[s_smp:e_smp]
            raw_chunk = " ".join(w["text"] for w in ch)
            if args.keep_footer and footer_text and idx == len(chunks) - 1:
                raw_chunk = f"{raw_chunk} {footer_text}".strip()
            text = clean_transcript(raw_chunk, strip_fillers=strip_fillers)
            chunk_unin = any(w.get("has_unin", False) for w in ch)
            reason = check_clip(clip, text, dur, speech_ts, s_smp, e_smp,
                                has_unin=chunk_unin, drop_unin=drop_unin)
            if reason:
                skip(f"{filename}#seg{idx}", reason)
                continue
            save_pair(f"{stem}_seg_{idx:04d}", clip, text, dur, filename)
            kept_here += 1

        if (i + 1) % 10 == 0 or i < 5 or kept_here == 0:
            cur_mb, peak_mb = get_rss_mb()
            print(f"[{i+1}/{len(df_raw)}] {filename} ({total_dur:.1f}s) -> {kept_here} clips | "
                  f"RAM: {cur_mb} MB (peak {peak_mb} MB)", flush=True)
        del audio, aligned_words, chunks
        gc.collect()

    pd.DataFrame(skipped, columns=["filename", "reason"]).to_csv(SKIPPED_CSV, index=False, encoding="utf-8")
    df_out = pd.DataFrame(rows)
    if df_out.empty:
        raise RuntimeError(f"No valid split clips produced. Check {SKIPPED_CSV}.")

    df_out.to_csv(MANIFEST_CSV, index=False, encoding="utf-8")
    total_hrs = df_out["duration"].sum() / 3600.0
    print(f"\nDone! Clips: {len(df_out)} | Total audio: {total_hrs:.2f} hrs ({df_out['duration'].sum()/60:.1f} min)")
    print(f"Outputs: {OUT_AUDIO_DIR}/, {OUT_TEXT_DIR}/, {MANIFEST_CSV}")
    print("Skip summary:", dict(stats) if stats else "nothing skipped", f"({SKIPPED_CSV})")


if __name__ == "__main__":
    main()
