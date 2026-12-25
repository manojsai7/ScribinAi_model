"""
pipeline/english_guard.py: Strict US-English decoding guard for multilingual Whisper checkpoints.

openai/whisper-large-v3-turbo has 11,636+ non-ASCII tokens (CJK, Hangul, Cyrillic, Arabic, etc.)
plus ~1,480 partial UTF-8 lead/continuation byte tokens. Setting language="en" alone only prefixes
<|en|> without masking non-English logits. This module builds an exact suppress_tokens ID list so
foreign scripts cannot be sampled during HF or CTranslate2 (faster-whisper) decoding.
"""
from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parent.parent

# Keep standard clinical/typographic symbols; suppress all other non-ASCII tokens.
ALLOWED_NON_ASCII_CHARS: Set[str] = set("°µ–—’‘“”±×÷≤≥•")

# Exact UTF-8 subword byte tokens required for smart quotes/apostrophes in Whisper BPE
_ALLOWED_SMART_QUOTE_BYTES = {"âĢ", "ĺ", "Ļ", "ľ", "Ŀ", "Â°", "âĢĵ", "âĢĶ"}

FOREIGN_SCRIPT_RE = re.compile(
    r"[\u0400-\u04FF"  # Cyrillic
    r"\u0590-\u05FF"   # Hebrew
    r"\u0600-\u06FF"   # Arabic
    r"\u0900-\u0DFF"   # Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada, Malayalam, Sinhala
    r"\u0E00-\u0E7F"   # Thai
    r"\u1100-\u11FF"   # Hangul Jamo
    r"\u1200-\u137F"   # Ethiopic
    r"\u3040-\u30FF"   # Hiragana / Katakana
    r"\u3130-\u318F"   # Hangul Compat Jamo
    r"\u4E00-\u9FFF"   # CJK Unified Ideographs
    r"\uAC00-\uD7AF"   # Hangul Syllables
    r"\U0001F300-\U0001FAFF]"  # Pictographs / Emoji
)


def has_foreign_script(text: str) -> bool:
    """Return True if text contains any non-English foreign script or replacement char."""
    if not text:
        return False
    return bool(FOREIGN_SCRIPT_RE.search(text)) or ("\ufffd" in text)


def strip_foreign_script_tokens(text: str) -> str:
    """Remove foreign-script characters and collapse whitespace."""
    cleaned = FOREIGN_SCRIPT_RE.sub(" ", text).replace("\ufffd", " ")
    return " ".join(cleaned.split()).strip()


def _is_suppressed_decoded_token(raw_key: str, decoded: str) -> bool:
    if raw_key.startswith("<|") and raw_key.endswith("|>"):
        return False
    if raw_key in _ALLOWED_SMART_QUOTE_BYTES:
        return False
    if "\ufffd" in decoded:
        return True
    if any(ord(ch) > 127 and ch not in ALLOWED_NON_ASCII_CHARS for ch in decoded):
        return True
    return False


def build_us_english_suppress_tokens(tokenizer_or_path: Any) -> List[int]:
    """Return sorted non-ASCII / foreign-script token IDs from a HF tokenizer or tokenizer.json path."""
    if isinstance(tokenizer_or_path, (str, Path)):
        p = Path(tokenizer_or_path)
        tok_json = p / "tokenizer.json" if p.is_dir() else p
        if not tok_json.is_file():
            return []
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_json))
        vocab = tok.get_vocab()
        suppressed: List[int] = []
        for raw_key, tid in vocab.items():
            if raw_key.startswith("<|") and raw_key.endswith("|>"):
                continue
            decoded = tok.decode([tid], skip_special_tokens=False)
            if _is_suppressed_decoded_token(raw_key, decoded):
                suppressed.append(int(tid))
        return sorted(set(suppressed))

    # HuggingFace WhisperTokenizer / WhisperTokenizerFast
    vocab = tokenizer_or_path.get_vocab()
    special_ids = set(getattr(tokenizer_or_path, "all_special_ids", ()) or ())
    suppressed = []
    for raw_key, tid in vocab.items():
        if int(tid) in special_ids or (raw_key.startswith("<|") and raw_key.endswith("|>")):
            continue
        decoded = tokenizer_or_path.decode([int(tid)], skip_special_tokens=False)
        if _is_suppressed_decoded_token(raw_key, decoded):
            suppressed.append(int(tid))
    return sorted(set(suppressed))


@lru_cache(maxsize=8)
def _cached_suppress_tokens_by_stat(tok_path_str: str, mtime_ns: int, size: int) -> Tuple[int, ...]:
    ids = build_us_english_suppress_tokens(tok_path_str)
    return tuple(ids) if ids else ()


def get_ct2_suppress_tokens(model_dir_or_id: str) -> List[int]:
    """Return sorted non-ASCII/foreign-script IDs for faster-whisper, keyed by tokenizer stat."""
    p = Path(model_dir_or_id)
    tok_json: Optional[Path] = None
    if p.is_dir():
        cand = p / "tokenizer.json"
        if cand.is_file():
            tok_json = cand
        else:
            # Prefer matching sibling merged/adapter tokenizer for the exact checkpoint name first
            for sibling_root in (p.parent.parent / "merged" / p.name, p.parent.parent / "adapters" / p.name):
                sib_tok = sibling_root / "tokenizer.json"
                if sib_tok.is_file():
                    tok_json = sib_tok
                    break
    if tok_json is None:
        adapters_dir = _REPO_ROOT / "models" / "adapters"
        for fallback in sorted(adapters_dir.glob("*/tokenizer.json")) if adapters_dir.is_dir() else []:
            tok_json = fallback
            logger.warning(
                "No sibling tokenizer.json found for %s; falling back to %s (verify vocab match).",
                model_dir_or_id,
                fallback,
            )
            break
    if tok_json is None or not tok_json.is_file():
        return []
    st = tok_json.stat()
    return list(_cached_suppress_tokens_by_stat(str(tok_json.resolve()), st.st_mtime_ns, st.st_size))


def ct2_has_alignment_heads(model_dir: str | Path) -> bool:
    """Verify whether a CTranslate2 Whisper directory contains alignment_heads in config.json."""
    cfg = Path(model_dir) / "config.json"
    if not cfg.is_file():
        return False
    try:
        data = json.loads(cfg.read_text(encoding="utf-8"))
        heads = data.get("alignment_heads")
        return isinstance(heads, list) and len(heads) > 0
    except Exception:
        return False


def ensure_ct2_alignment_heads(ct2_dir: str | Path, merged_dir: Optional[str | Path] = None) -> bool:
    """Ensure CTranslate2 config.json carries alignment_heads from merged generation_config if missing."""
    ct2_cfg = Path(ct2_dir) / "config.json"
    if not ct2_cfg.is_file():
        return False
    try:
        cfg_data = json.loads(ct2_cfg.read_text(encoding="utf-8"))
    except Exception:
        return False
    if isinstance(cfg_data.get("alignment_heads"), list) and cfg_data["alignment_heads"]:
        return True

    search_dirs: List[Path] = [Path(ct2_dir)]
    if merged_dir is not None:
        search_dirs.append(Path(merged_dir))
    for sd in search_dirs:
        gen_cfg = sd / "generation_config.json"
        if gen_cfg.is_file():
            try:
                gdata = json.loads(gen_cfg.read_text(encoding="utf-8"))
                heads = gdata.get("alignment_heads")
                if isinstance(heads, list) and heads:
                    cfg_data["alignment_heads"] = heads
                    try:
                        ct2_cfg.write_text(json.dumps(cfg_data, indent=2), encoding="utf-8")
                    except OSError as exc:
                        logger.warning("Read-only CT2 config %s; skipping alignment_heads write: %s", ct2_cfg, exc)
                        return False
                    return True
            except Exception:
                pass
    return False
