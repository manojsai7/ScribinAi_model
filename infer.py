"""
infer.py: Unified local/cloud inference engine for ScribinAI fine-tuned Whisper models.

Supports 3 model layouts automatically (priority order for speed & low RAM):
  1. models/ct2/<doctor_id>/      (CTranslate2 faster-whisper INT8/FP16 — fastest on CPU & GPU)
  2. models/merged/<doctor_id>/   (Merged Hugging Face Whisper checkpoint)
  3. models/adapters/<doctor_id>/ (Base Whisper + PEFT LoRA adapter — Strategy B)

Handles full-length recordings (>30s) via Silero VAD speech-pause chunking, locks
language="en" & task="transcribe", and applies Layer-2 deterministic post-processing.

Usage:
    python infer.py --audio path/to/recording.m4a --doctor DC-22248
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from difflib import SequenceMatcher
from functools import lru_cache
import gc
import inspect
import json
import logging
import math
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import soundfile as sf

from eval_metrics import split_header
from pipeline import WordToken
from pipeline.english_guard import (
    build_us_english_suppress_tokens,
    ct2_has_alignment_heads,
    ensure_ct2_alignment_heads,
    get_ct2_suppress_tokens,
)
from pipeline.lexicon import DEFAULT_LEXICON_PATH
from pipeline.runner import process_asr_segments
from postprocess import clean_ws

SR = 16000
MAX_DIRECT_SEC = 28.0
TARGET_CHUNK_SEC = 22.0
OVERLAP_SEC = 1.0
PAD_SEC = 0.25
DEFAULT_BASE_MODEL = "openai/whisper-large-v3-turbo"
DEFAULT_BEAM_SIZE = 5
logger = logging.getLogger(__name__)
CLINICAL_HOTWORDS = (
    "Cymbalta, duloxetine, rosuvastatin, Celebrex, meclizine, gabapentin, Xeomin, Dysport, "
    "Jeuveau, Sculptra, ACDF, discectomy, rhizotomy, tenosynovectomy, tenovaginectomy, "
    "subarticular, subtotal, facetectomy, medial facetectomy, afebrile, HEENT, PERRLA, EOMI, "
    "rhytides, glabella, trachea, nondistended, Spurling, brachioradialis, myelogram, "
    "facet, cervical, lumbar, radiculopathy, spondylolisthesis, osteophyte, foraminal, stenosis"
)
_PRIORITY_SURGICAL_HOTWORDS = (
    "tenosynovectomy",
    "tenovaginectomy",
    "subarticular",
    "subtotal",
    "facetectomy",
    "medial facetectomy",
)
_PRIORITY_CLINICAL_HOTWORDS = (
    "Jardiance",
    "Janumet",
    "Mobic",
    "rosuvastatin",
    "brachioradialis",
    "supraspinatus",
    "Hoffmann",
    "impingement",
    "pinprick",
    "Spurling",
    "sacroiliac",
    "normocephalic",
    "atraumatic",
)


@lru_cache(maxsize=4)
def _build_clinical_hotwords_cached(path_str: str, mtime_ns: int, size: int, max_terms: int) -> str:
    try:
        data = json.loads(Path(path_str).read_text(encoding="utf-8"))
        top_freq = list((data.get("top_corpus_terms") or {}).keys())
        singles = data.get("single_terms") or {}
        multi_phrases = data.get("multi_phrases") or {}
        chosen: List[str] = []
        seen: Set[str] = set()
        for term in (*_PRIORITY_SURGICAL_HOTWORDS, *_PRIORITY_CLINICAL_HOTWORDS):
            if len(chosen) >= max_terms:
                break
            tl = term.lower()
            if tl not in seen:
                # Preserve curated TitleCase if lexicon entry is lowercase (e.g. "jardiance" -> "Jardiance")
                lex_val = singles.get(tl) or multi_phrases.get(tl)
                display = term if (term[:1].isupper() and lex_val and lex_val.islower()) else (lex_val or term)
                chosen.append(display)
                seen.add(tl)
        for t in top_freq:
            if len(chosen) >= max_terms // 2:
                break
            tl = t.lower()
            if tl in singles and len(t) >= 4 and tl not in seen:
                chosen.append(singles[tl])
                seen.add(tl)
        for k, v in singles.items():
            if len(chosen) >= max_terms:
                break
            if len(v) >= 4 and (v.isupper() or any(suf in k for suf in ("statin", "prazole", "ectomy", "otomy", "plasty", "pathy", "tox", "mab", "nib", "caine", "pam", "pine"))):
                if k not in seen:
                    chosen.append(v)
                    seen.add(k)
        return ", ".join(chosen) if chosen else CLINICAL_HOTWORDS
    except Exception:
        return CLINICAL_HOTWORDS


def _build_clinical_hotwords(lexicon_path: Path | str = DEFAULT_LEXICON_PATH, max_terms: int = 120) -> str:
    """Dynamically build balanced multi-specialty ASR hotwords from the built clinical lexicon."""
    p = Path(lexicon_path)
    if not p.is_file():
        return CLINICAL_HOTWORDS
    st = p.stat()
    return _build_clinical_hotwords_cached(str(p.resolve()), st.st_mtime_ns, st.st_size, max_terms)


def decode_audio_16k(audio_path: str | Path) -> np.ndarray:
    """Decode .wav, .m4a, .mp3, .webm, .ogg, .flac, .dss into 16 kHz mono float32 numpy array."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    if path.suffix.lower() == ".wav":
        try:
            info = sf.info(str(path))
            if info.samplerate == SR and info.channels == 1:
                arr, _ = sf.read(str(path), dtype="float32")
                return arr
        except Exception:
            pass

    cmd = [
        "ffmpeg", "-nostdin", "-threads", "1", "-i", str(path),
        "-f", "f32le", "-ac", "1", "-acodec", "pcm_f32le", "-ar", str(SR),
        "-loglevel", "error", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"ffmpeg failed decoding {path.name}: {err or 'unknown error'}")
    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if audio.size == 0:
        raise ValueError(f"Decoded audio is empty: {path.name}")
    return audio


def vad_chunk_audio(
    audio: np.ndarray,
    vad_model: Any = None,
    max_chunk_sec: float = TARGET_CHUNK_SEC,
    max_direct_sec: float = MAX_DIRECT_SEC,
    pad_sec: float = PAD_SEC,
) -> List[Tuple[float, float]]:
    """Split >28s audio at natural Silero VAD speech pauses so every chunk is <=28s."""
    total_sec = len(audio) / SR
    if total_sec <= max_direct_sec:
        return [(0.0, total_sec)]

    if vad_model is None:
        from silero_vad import load_silero_vad
        vad_model = load_silero_vad()

    from silero_vad import get_speech_timestamps
    import torch

    speech_ts = get_speech_timestamps(
        torch.from_numpy(audio),
        vad_model,
        sampling_rate=SR,
        threshold=0.35,
        # Measured on 41 long-form sessions (78.8 min): 200ms cuts hard splits 68%, WER -1.34%, NUM +3.57%, time -1.8%
        min_silence_duration_ms=200,
        speech_pad_ms=200,
    )
    if not speech_ts:
        chunks = []
        t = 0.0
        while t < total_sec:
            end = min(total_sec, t + max_chunk_sec)
            chunks.append((t, end))
            if end >= total_sec:
                break
            t = max(0.0, end - OVERLAP_SEC)
        return chunks

    # Merge tiny < 0.5s micro-speech islands with nearest neighbor to prevent dropping soft starters
    raw_spans = [(s["start"] / SR, s["end"] / SR) for s in speech_ts]
    spans: List[Tuple[float, float]] = []
    for s, e in raw_spans:
        if spans and ((e - s) < 0.5 or (s - spans[-1][1]) < 0.35) and (e - spans[-1][0]) <= max_chunk_sec:
            spans[-1] = (spans[-1][0], e)
        else:
            spans.append((s, e))

    grouped: List[Tuple[float, float]] = []
    cur_s, cur_e = spans[0]

    for s, e in spans[1:]:
        if (e - cur_s) <= max_chunk_sec:
            cur_e = e
        else:
            grouped.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    grouped.append((cur_s, cur_e))

    # Split any single oversized continuous speech segment with 1.0s boundary overlap
    final_chunks: List[Tuple[float, float]] = []
    for s, e in grouped:
        if (e - s) <= max_direct_sec:
            final_chunks.append((max(0.0, s - pad_sec), min(total_sec, e + pad_sec)))
        else:
            t = s
            while t < e:
                nxt = min(e, t + max_chunk_sec)
                final_chunks.append((max(0.0, t - pad_sec), min(total_sec, nxt + pad_sec)))
                if nxt >= e:
                    break
                t = max(s, nxt - OVERLAP_SEC)
    return final_chunks


def _has_valid_weights(kind: str, entry: Path) -> bool:
    if not entry.is_dir():
        return False
    if kind == "ct2":
        mb = entry / "model.bin"
        return mb.is_file() and mb.stat().st_size > 0
    if kind == "merged":
        if not (entry / "config.json").is_file():
            return False
        return any((entry / w).is_file() and (entry / w).stat().st_size > 0 for w in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json"))
    if kind == "adapters":
        if not (entry / "adapter_config.json").is_file():
            return False
        return any((entry / w).is_file() and (entry / w).stat().st_size > 0 for w in ("adapter_model.safetensors", "adapter_model.bin"))
    return False


def discover_doctors(models_root: str | Path = "models") -> List[Dict[str, Any]]:
    """List verified fine-tuned doctor IDs with actual weight files on disk under models/."""
    root = Path(models_root)
    by_doc: Dict[str, Dict[str, Any]] = {}

    for kind in ("ct2", "merged", "adapters"):
        sub = root / kind
        if not sub.is_dir():
            continue
        for entry in sorted(sub.iterdir()):
            if _has_valid_weights(kind, entry):
                rec = by_doc.setdefault(entry.name, {"doctor_id": entry.name, "backends": []})
                rec["backends"].append(kind)

    return [by_doc[k] for k in sorted(by_doc)]


def _general_model_id() -> str:
    return os.environ.get("SCRIBIN_GENERAL_MODEL_ID", "GENERAL_v2").strip() or "GENERAL_v2"


def _fallback_to_general_enabled() -> bool:
    return os.environ.get("SCRIBIN_FALLBACK_TO_GENERAL", "false").strip().lower() in ("1", "true", "yes")


def resolve_model_source(
    doctor_id: str,
    models_root: str | Path = "models",
    allow_base_fallback: bool = False,
    base_model_id: str = DEFAULT_BASE_MODEL,
) -> Tuple[str, str]:
    """Return (backend_type, path_or_model_id) for doctor_id after verifying model weights exist."""
    root = Path(models_root)
    did = (doctor_id or "").strip()
    candidates = [did] if did else []
    gen_id = _general_model_id()
    if did == "GENERAL" and gen_id != "GENERAL":
        candidates = [gen_id, "GENERAL"] if _fallback_to_general_enabled() else [gen_id]

    for cand in candidates:
        for kind, btype in (("ct2", "ct2"), ("merged", "hf_merged"), ("adapters", "hf_adapter")):
            cand_dir = root / kind / cand
            if _has_valid_weights(kind, cand_dir):
                return btype, str(cand_dir)

    if _fallback_to_general_enabled() and gen_id not in candidates:
        for kind, btype in (("ct2", "ct2"), ("merged", "hf_merged"), ("adapters", "hf_adapter")):
            gen_dir = root / kind / gen_id
            if _has_valid_weights(kind, gen_dir):
                return btype, str(gen_dir)

    if allow_base_fallback:
        return "ct2_base", "large-v3-turbo"

    raise FileNotFoundError(
        f"No fine-tuned model found locally for '{doctor_id}' under '{root}/'. "
        f"Download from S3 first (e.g. aws s3 sync s3://scribinai-dataset-us/models/adapters/{doctor_id} "
        f"models/adapters/{doctor_id}) or enable base fallback for UI testing."
    )


@dataclass
class _LoadedBackend:
    backend: str
    source: str
    device: str
    compute_type: str
    model: Any
    processor: Any = None
    date_style: str = "mdyy"
    name_case: str = "title"
    suppress_tokens: Optional[List[int]] = None
    supports_word_timestamps: bool = False
    transcribe_params: Set[str] = field(default_factory=set)
    decode_overrides: Dict[str, Any] = field(default_factory=dict)
    enc_local: Any = field(default_factory=threading.local)
    decode_lock: threading.Lock = field(default_factory=threading.Lock)
    batched_pipeline: Any = None
    batched_transcribe_params: Set[str] = field(default_factory=set)
    doctor_id: str = ""


def _read_decode_overrides(model_dir: str) -> Dict[str, Any]:
    """Read validated per-model CT2 decoding overrides from scribinai_meta.json."""
    p = Path(model_dir)
    meta = p / "scribinai_meta.json" if p.is_dir() else None
    if meta is None or not meta.is_file():
        return {}
    try:
        raw = json.loads(meta.read_text(encoding="utf-8")).get("decode_overrides")
    except Exception as exc:
        logger.warning("Failed to read decode_overrides from %s: %s", meta, exc)
        return {}
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, Any] = {}
    if "temperature" in raw:
        tv = raw["temperature"]
        if isinstance(tv, (int, float)) and not isinstance(tv, bool) and 0.0 <= float(tv) <= 1.0:
            out["temperature"] = float(tv)
        elif isinstance(tv, (list, tuple)) and tv:
            vals = [float(x) for x in tv if isinstance(x, (int, float)) and not isinstance(x, bool) and 0.0 <= float(x) <= 1.0]
            if len(vals) == len(tv):
                out["temperature"] = tuple(vals)
    if "repetition_penalty" in raw:
        rv = raw["repetition_penalty"]
        if isinstance(rv, (int, float)) and not isinstance(rv, bool) and 1.0 <= float(rv) <= 2.0:
            out["repetition_penalty"] = float(rv)
    if "beam_size" in raw:
        bv = raw["beam_size"]
        if isinstance(bv, int) and not isinstance(bv, bool) and 1 <= bv <= 10:
            out["beam_size"] = int(bv)
    if "compute_type" in raw:
        cv = raw["compute_type"]
        if isinstance(cv, str) and cv in (
            "float16", "int8_float16", "int8", "bfloat16", "int8_bfloat16", "float32", "int8_float32"
        ):
            out["compute_type"] = cv
    if "patience" in raw:
        pv = raw["patience"]
        if isinstance(pv, (int, float)) and not isinstance(pv, bool) and 0.5 <= float(pv) <= 3.0:
            out["patience"] = float(pv)
    if "no_repeat_ngram_size" in raw:
        nv = raw["no_repeat_ngram_size"]
        if isinstance(nv, int) and not isinstance(nv, bool) and 0 <= nv <= 10:
            out["no_repeat_ngram_size"] = int(nv)
    if "without_timestamps" in raw and isinstance(raw["without_timestamps"], bool):
        out["without_timestamps"] = bool(raw["without_timestamps"])
    if "word_timestamps" in raw and isinstance(raw["word_timestamps"], bool):
        out["word_timestamps"] = bool(raw["word_timestamps"])
    return out


def _read_clinic_style(model_dir: str) -> Tuple[str, str]:
    p = Path(model_dir)
    if p.is_dir():
        meta = p / "scribinai_meta.json"
        if meta.is_file():
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                return data.get("date_style", "mdyy"), data.get("name_case", "title")
            except Exception as exc:
                logger.warning("Failed to parse %s: %s", meta, exc)
    return "mdyy", "title"


def _norm_overlap_token(token: str) -> str:
    return re.sub(r"[^\w']", "", token.lower())


def _trim_overlap_words(
    words: List[WordToken],
    trimmed_tokens: List[str],
    remaining_tokens: List[str],
    prev_end: float,
) -> List[WordToken]:
    """Consume leading WordTokens matching trimmed_tokens so words stay 1:1 with raw_seg."""
    if not words:
        return words

    trimmed_norm = "".join(_norm_overlap_token(t) for t in trimmed_tokens)
    n_words = len(words)
    wi = 0
    aligned = False

    if not trimmed_norm:
        while wi < n_words and wi < len(trimmed_tokens) and not _norm_overlap_token(words[wi].word):
            wi += 1
        aligned = wi > 0
    else:
        acc = ""
        probe = 0
        while probe < n_words:
            w_norm = _norm_overlap_token(words[probe].word)
            acc += w_norm
            probe += 1
            if acc == trimmed_norm:
                wi = probe
                aligned = True
                break
            if len(acc) > len(trimmed_norm) or not trimmed_norm.startswith(acc):
                break

    if aligned:
        next_rem_is_punct = bool(remaining_tokens) and not _norm_overlap_token(remaining_tokens[0])
        if not next_rem_is_punct:
            while wi < n_words and not _norm_overlap_token(words[wi].word):
                wi += 1
        return words[wi:]

    trimmed_by_ts = [w for w in words if float(w.end) > (prev_end - 0.12)]
    return trimmed_by_ts if trimmed_by_ts else words[min(len(trimmed_tokens), len(words)):]


def _parse_pinned_doctors() -> Set[str]:
    """Return upper-cased doctor IDs that should stay pinned in VRAM LRU cache."""
    raw = os.environ.get("SCRIBIN_PINNED_DOCTORS", "GENERAL_v2")
    return {tok.strip().upper() for tok in raw.split(",") if tok.strip()}


def _resolve_max_cached_models(has_cuda: bool, total_memory_bytes: int = 0) -> int:
    """Resolve LRU model cache size from env (1..16) or available GPU VRAM."""
    raw = os.environ.get("SCRIBIN_MAX_CACHED_MODELS", "").strip()
    if raw:
        try:
            return max(1, min(16, int(raw)))
        except ValueError:
            logger.warning("Invalid SCRIBIN_MAX_CACHED_MODELS=%r; falling back to VRAM default.", raw)
    if has_cuda:
        if total_memory_bytes >= 20 * (1024 ** 3):
            return 6
        if total_memory_bytes >= 12 * (1024 ** 3):
            return 3
    return 1


def _get_ct2_batch_size() -> int:
    """CT2 BatchedInferencePipeline batch size for long audio (>30s); set 0 to force serial."""
    raw = os.environ.get("SCRIBIN_CT2_BATCH_SIZE", "8").strip()
    try:
        val = int(raw)
    except ValueError:
        return 8
    return val if val >= 2 else 0


class TranscriberEngine:
    """Lazy-loading, thread-safe, VRAM-aware LRU inference engine caching active model(s) + Silero VAD."""

    def __init__(self, models_root: str | Path = "models", base_model_id: str = DEFAULT_BASE_MODEL):
        self.models_root = Path(models_root)
        self.base_model_id = base_model_id
        self._cache: OrderedDict[Tuple[str, str, bool], _LoadedBackend] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._vad_lock = threading.Lock()
        self._vad_model: Any = None
        self.pinned_doctors: Set[str] = _parse_pinned_doctors()
        self.ct2_batch_size: int = _get_ct2_batch_size()

    def _is_pinned_entry(self, entry: _LoadedBackend) -> bool:
        if not self.pinned_doctors:
            return False
        doc_up = (entry.doctor_id or "").strip().upper()
        if doc_up and doc_up in self.pinned_doctors:
            return True
        src_name = Path(entry.source).name.strip().upper() if entry.source else ""
        return bool(src_name and src_name in self.pinned_doctors)

    def _evict_lru_locked(self, max_cached: int) -> bool:
        """Evict LRU entries until len(self._cache) < max_cached, skipping pinned models first."""
        evicted_any = False
        while len(self._cache) >= max_cached:
            evict_key = None
            for k, entry in self._cache.items():
                if not self._is_pinned_entry(entry):
                    evict_key = k
                    break
            if evict_key is None:
                # Only pinned entries remain and cache is still at hard cap.
                evict_key = next(iter(self._cache))
            evicted = self._cache.pop(evict_key)
            del evicted
            evicted_any = True
        return evicted_any

    def _get_vad(self):
        with self._vad_lock:
            if self._vad_model is None:
                from silero_vad import load_silero_vad
                self._vad_model = load_silero_vad()
            return self._vad_model

    def _load_backend(self, doctor_id: str, allow_base_fallback: bool) -> _LoadedBackend:
        backend, source = resolve_model_source(
            doctor_id, self.models_root, allow_base_fallback=allow_base_fallback, base_model_id=self.base_model_id
        )
        key = (backend, source, bool(allow_base_fallback))
        with self._cache_lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]

            import torch

            has_cuda = bool(torch.cuda.is_available())
            device = "cuda" if has_cuda else "cpu"
            total_mem = 0
            if has_cuda:
                try:
                    total_mem = int(torch.cuda.get_device_properties(0).total_memory)
                except Exception:
                    total_mem = 0
            max_cached = _resolve_max_cached_models(has_cuda, total_mem)

            evicted_any = self._evict_lru_locked(max_cached)
            if evicted_any:
                gc.collect()
                if has_cuda:
                    try:
                        torch.cuda.empty_cache()
                    except Exception as exc:
                        logger.debug("torch.cuda.empty_cache() skipped: %s", exc)

            date_style, name_case = _read_clinic_style(source)
            decode_overrides = _read_decode_overrides(source)

            if backend in ("ct2", "ct2_base"):
                from faster_whisper import WhisperModel
                src_dir = Path(source)
                if backend == "ct2" and src_dir.is_dir() and not (src_dir / "preprocessor_config.json").is_file():
                    p_cfg = src_dir / "processor_config.json"
                    if p_cfg.is_file():
                        try:
                            fe = json.loads(p_cfg.read_text(encoding="utf-8")).get("feature_extractor")
                            if isinstance(fe, dict):
                                (src_dir / "preprocessor_config.json").write_text(json.dumps(fe, indent=2), encoding="utf-8")
                        except OSError as exc:
                            logger.warning("Read-only CT2 dir %s; skipping preprocessor_config.json patch: %s", src_dir, exc)
                        except Exception as exc:
                            logger.warning("Could not patch preprocessor_config.json in %s: %s", src_dir, exc)
                if backend == "ct2" and src_dir.is_dir():
                    try:
                        ensure_ct2_alignment_heads(src_dir, self.models_root / "merged" / doctor_id)
                    except OSError as exc:
                        logger.warning("Could not update alignment_heads in %s: %s", src_dir, exc)
                    supports_wt = ct2_has_alignment_heads(src_dir)
                else:
                    supports_wt = True
                compute_type = decode_overrides.get("compute_type", "float16") if has_cuda else "int8"
                fw_model = WhisperModel(source, device=device, compute_type=compute_type, cpu_threads=4)
                suppress = [] if backend == "ct2" else get_ct2_suppress_tokens(source)
                try:
                    sig_params = set(inspect.signature(fw_model.transcribe).parameters.keys())
                except Exception:
                    sig_params = set()
                loaded = _LoadedBackend(
                    backend, source, device, compute_type, fw_model, None,
                    date_style, name_case, suppress, supports_wt, sig_params, decode_overrides,
                    doctor_id=doctor_id,
                )
                if hasattr(fw_model, "encode"):
                    _orig_encode = fw_model.encode
                    _enc_local = loaded.enc_local

                    def _capturing_encode(features, _orig=_orig_encode, _loc=_enc_local):
                        out = _orig(features)
                        if getattr(_loc, "active", False):
                            _loc.count = getattr(_loc, "count", 0) + 1
                            _loc.last = out
                        return out

                    fw_model.encode = _capturing_encode
            else:
                from transformers import WhisperForConditionalGeneration, WhisperProcessor
                dtype = torch.bfloat16 if (has_cuda and torch.cuda.is_bf16_supported()) else (
                    torch.float16 if has_cuda else torch.float32
                )
                compute_type = str(dtype).replace("torch.", "")
                if backend == "hf_merged":
                    processor = WhisperProcessor.from_pretrained(source, language="en", task="transcribe")
                    hf_model = WhisperForConditionalGeneration.from_pretrained(source, torch_dtype=dtype)
                else:
                    from peft import PeftModel
                    base_id = self.base_model_id
                    cfg_path = Path(source) / "adapter_config.json"
                    if cfg_path.is_file():
                        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                        base_id = cfg.get("base_model_name_or_path", base_id)
                    processor = WhisperProcessor.from_pretrained(base_id, language="en", task="transcribe")
                    base = WhisperForConditionalGeneration.from_pretrained(base_id, torch_dtype=dtype)
                    hf_model = PeftModel.from_pretrained(base, source).merge_and_unload()

                en_suppress = build_us_english_suppress_tokens(processor.tokenizer)
                hf_model.config.forced_decoder_ids = None
                hf_model.generation_config.forced_decoder_ids = None
                hf_model.generation_config.language = "en"
                hf_model.generation_config.task = "transcribe"
                hf_model.generation_config.suppress_tokens = en_suppress
                hf_model.generation_config.no_repeat_ngram_size = 5
                hf_model.to(device).eval()
                loaded = _LoadedBackend(
                    backend, source, device, compute_type, hf_model, processor,
                    date_style, name_case, en_suppress, False,
                    doctor_id=doctor_id,
                )

            self._cache[key] = loaded
            return loaded

    def _transcribe_chunk_with_words(
        self,
        loaded: _LoadedBackend,
        chunk_audio: np.ndarray,
        offset_sec: float = 0.0,
        beam_size: Optional[int] = None,
        word_timestamps: Optional[bool] = None,
    ) -> Tuple[str, List[WordToken]]:
        ov = loaded.decode_overrides or {}
        eff_beam = max(1, int(beam_size if beam_size is not None else ov.get("beam_size", DEFAULT_BEAM_SIZE)))
        if loaded.backend in ("ct2", "ct2_base"):
            without_ts = bool(ov.get("without_timestamps", False))
            if word_timestamps is None:
                default_wt = bool(ov.get("word_timestamps", loaded.supports_word_timestamps))
                use_wt = False if without_ts else bool(default_wt and loaded.supports_word_timestamps)
            else:
                use_wt = False if without_ts else bool(word_timestamps and loaded.supports_word_timestamps)
            kw: Dict[str, Any] = {
                "language": "en",
                "task": "transcribe",
                "beam_size": eff_beam,
                "vad_filter": False,
                "no_repeat_ngram_size": int(ov.get("no_repeat_ngram_size", 5)),
                "suppress_tokens": [] if loaded.backend == "ct2" else (loaded.suppress_tokens if loaded.suppress_tokens is not None else []),
                "condition_on_previous_text": False,
                "word_timestamps": use_wt,
            }
            if "without_timestamps" in loaded.transcribe_params and "without_timestamps" in ov:
                kw["without_timestamps"] = without_ts
            if "temperature" in loaded.transcribe_params:
                kw["temperature"] = ov.get("temperature", 0.0)
            if "patience" in loaded.transcribe_params and kw["beam_size"] > 1:
                kw["patience"] = float(ov.get("patience", 1.0))
            if "without_timestamps" in loaded.transcribe_params and "without_timestamps" in ov:
                kw["without_timestamps"] = bool(ov["without_timestamps"])
            if "word_timestamps" in ov and ov["word_timestamps"] is False:
                kw["word_timestamps"] = False
            if "repetition_penalty" in loaded.transcribe_params:
                kw["repetition_penalty"] = ov.get("repetition_penalty", 1.05)
            if "no_speech_threshold" in loaded.transcribe_params:
                kw["no_speech_threshold"] = 0.75
            if "log_prob_threshold" in loaded.transcribe_params:
                kw["log_prob_threshold"] = -1.5
            if "compression_ratio_threshold" in loaded.transcribe_params:
                kw["compression_ratio_threshold"] = 2.6
            if "hotwords" in loaded.transcribe_params and loaded.backend == "ct2_base":
                kw["hotwords"] = _build_clinical_hotwords()
            try:
                segs, _ = loaded.model.transcribe(chunk_audio, **kw)
                seg_list = list(segs)
            except Exception:
                if kw.get("word_timestamps"):
                    kw["word_timestamps"] = False
                    loaded.supports_word_timestamps = False
                    segs, _ = loaded.model.transcribe(chunk_audio, **kw)
                    seg_list = list(segs)
                else:
                    raise

            words: List[WordToken] = []
            logprobs: List[float] = []
            for s in seg_list:
                lp = getattr(s, "avg_logprob", None)
                if isinstance(lp, (int, float)) and not isinstance(lp, bool) and math.isfinite(float(lp)):
                    logprobs.append(float(lp))
                for w in (getattr(s, "words", None) or ()):
                    wt = str(getattr(w, "word", "")).strip()
                    if wt:
                        words.append(WordToken(
                            word=wt,
                            start=offset_sec + float(getattr(w, "start", 0.0)),
                            end=offset_sec + float(getattr(w, "end", 0.0)),
                            prob=float(getattr(w, "probability", 1.0)),
                        ))
            enc_local = getattr(loaded, "enc_local", None)
            if enc_local is not None:
                enc_local.last_avg_logprob = (sum(logprobs) / len(logprobs)) if logprobs else None
            return clean_ws(" ".join(s.text for s in seg_list)), words

        import torch
        dtype = next(loaded.model.parameters()).dtype
        feats = loaded.processor.feature_extractor(chunk_audio, sampling_rate=SR, return_tensors="pt").input_features
        feats = feats.to(device=loaded.device, dtype=dtype)
        gen_kw: Dict[str, Any] = {
            "input_features": feats,
            "num_beams": eff_beam,
            "max_new_tokens": 448,
            "language": "en",
            "task": "transcribe",
            "no_repeat_ngram_size": int(ov.get("no_repeat_ngram_size", 5)),
            "repetition_penalty": float(ov.get("repetition_penalty", 1.05)),
        }
        if loaded.suppress_tokens:
            gen_kw["suppress_tokens"] = loaded.suppress_tokens
        with torch.inference_mode():
            pred_ids = loaded.model.generate(**gen_kw)
        return clean_ws(loaded.processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)[0]), []

    def _transcribe_chunk(
        self,
        loaded: _LoadedBackend,
        chunk_audio: np.ndarray,
        beam_size: int = DEFAULT_BEAM_SIZE,
        offset_sec: float = 0.0,
    ) -> str:
        txt, _ = self._transcribe_chunk_with_words(
            loaded,
            chunk_audio,
            offset_sec=offset_sec,
            beam_size=beam_size,
        )
        return txt

    def _extract_ct2_nbest(
        self,
        loaded: _LoadedBackend,
        chunk_audio: np.ndarray,
        beam_size: int = DEFAULT_BEAM_SIZE,
        num_hypotheses: int = 3,
        encoder_output: Any = None,
    ) -> List[Dict[str, Any]]:
        """Extract top-N beam hypotheses from CTranslate2 for low-confidence chunks (used by Stage 6 GER)."""
        if loaded.backend not in ("ct2", "ct2_base") or beam_size < 2 or num_hypotheses < 2:
            return []
        try:
            import ctranslate2

            fw = loaded.model
            tok = fw.hf_tokenizer
            if encoder_output is not None:
                enc_out = encoder_output
            else:
                n_samples = int(getattr(fw.feature_extractor, "n_samples", 30 * SR))
                wav_pad = (
                    np.pad(chunk_audio, (0, n_samples - len(chunk_audio)), mode="constant")
                    if len(chunk_audio) < n_samples
                    else chunk_audio[:n_samples]
                )
                feats = fw.feature_extractor(wav_pad)
                n_frames = min(feats.shape[-1], 3000)
                padded = np.full((1, feats.shape[0], 3000), -1.5, dtype=np.float32)
                padded[0, :, :n_frames] = feats[:, :n_frames]
                enc_out = fw.model.encode(ctranslate2.StorageView.from_array(padded))

            prompt_ids = [
                tok.token_to_id("<|startoftranscript|>"),
                tok.token_to_id("<|en|>"),
                tok.token_to_id("<|transcribe|>"),
                tok.token_to_id("<|notimestamps|>"),
            ]
            if any(pid is None for pid in prompt_ids):
                return []

            ov = loaded.decode_overrides or {}
            res = fw.model.generate(
                enc_out,
                [prompt_ids],
                beam_size=max(int(beam_size), int(num_hypotheses)),
                num_hypotheses=int(num_hypotheses),
                return_scores=True,
                max_length=256,
                no_repeat_ngram_size=int(ov.get("no_repeat_ngram_size", 5)),
                repetition_penalty=float(ov.get("repetition_penalty", 1.05)),
            )
            alts: List[Dict[str, Any]] = []
            seen: Set[str] = set()
            for seq, sc in zip(res[0].sequences_ids, res[0].scores):
                txt = clean_ws(tok.decode(seq, skip_special_tokens=True))
                tl = txt.lower()
                if txt and tl not in seen:
                    seen.add(tl)
                    alts.append({"text": txt, "score": round(float(sc), 4)})
            return alts
        except Exception as exc:
            logger.debug("CT2 N-best extraction skipped: %s", exc)
            return []

    def transcribe_file(
        self,
        audio_path: str | Path,
        doctor_id: str = "DC-22248",
        apply_postprocess: bool = True,
        rewrite_commands: bool = True,
        normalize_dates: bool = True,
        apply_lexicon: bool = True,
        allow_base_fallback: bool = False,
        beam_size: Optional[int] = None,
        word_timestamps: Optional[bool] = None,
    ) -> Dict[str, Any]:
        t0 = time.time()
        audio = decode_audio_16k(audio_path)
        audio_dur = round(len(audio) / SR, 2)

        loaded = self._load_backend(doctor_id, allow_base_fallback=allow_base_fallback)
        resolved_model_id = (
            Path(loaded.source).name if loaded.backend in ("ct2", "hf_merged", "hf_adapter") else loaded.source
        )
        req_id = (doctor_id or "").strip()
        gen_id = _general_model_id()
        used_general_fallback = (
            loaded.backend in ("ct2", "hf_merged", "hf_adapter")
            and bool(req_id)
            and req_id != resolved_model_id
            and resolved_model_id.upper() in {gen_id.upper(), "GENERAL"}
        )
        eff_beam = max(1, int(beam_size if beam_size is not None else (loaded.decode_overrides or {}).get("beam_size", DEFAULT_BEAM_SIZE)))
        raw_segments = []
        n_best_segments: List[Dict[str, Any]] = []
        batched_done = False
        if self.ct2_batch_size >= 2 and audio_dur > MAX_DIRECT_SEC and loaded.backend in ("ct2", "ct2_base"):
            try:
                from faster_whisper import BatchedInferencePipeline
                ov = loaded.decode_overrides or {}
                without_ts = bool(ov.get("without_timestamps", False))
                if word_timestamps is None:
                    default_wt = bool(ov.get("word_timestamps", loaded.supports_word_timestamps))
                    use_wt = False if without_ts else bool(default_wt and loaded.supports_word_timestamps)
                else:
                    use_wt = False if without_ts else bool(word_timestamps and loaded.supports_word_timestamps)
                raw_temp = ov.get("temperature", 0.0)
                if isinstance(raw_temp, (tuple, list)):
                    batch_temp = float(raw_temp[0]) if raw_temp else 0.0
                else:
                    batch_temp = float(raw_temp)
                b_kw: Dict[str, Any] = {
                    "batch_size": int(self.ct2_batch_size),
                    "language": "en",
                    "task": "transcribe",
                    "beam_size": eff_beam,
                    "no_repeat_ngram_size": int(ov.get("no_repeat_ngram_size", 5)),
                    "repetition_penalty": float(ov.get("repetition_penalty", 1.05)),
                    "temperature": batch_temp,
                    "word_timestamps": use_wt,
                    "suppress_tokens": [] if loaded.backend == "ct2" else (loaded.suppress_tokens if loaded.suppress_tokens is not None else []),
                }
                if eff_beam > 1 and "patience" in ov:
                    b_kw["patience"] = float(ov["patience"])
                with loaded.decode_lock:
                    if loaded.batched_pipeline is None:
                        loaded.batched_pipeline = BatchedInferencePipeline(model=loaded.model)
                        try:
                            loaded.batched_transcribe_params = set(inspect.signature(loaded.batched_pipeline.transcribe).parameters.keys())
                        except Exception:
                            loaded.batched_transcribe_params = set()
                    bp = loaded.batched_pipeline
                    bp_params = loaded.batched_transcribe_params
                    if "without_timestamps" in bp_params and "without_timestamps" in ov:
                        b_kw["without_timestamps"] = without_ts
                    if "no_speech_threshold" in bp_params:
                        b_kw["no_speech_threshold"] = 0.75
                    b_segs, _ = bp.transcribe(audio, **b_kw)
                    for idx, s in enumerate(list(b_segs)):
                        txt = clean_ws(s.text)
                        if not txt:
                            continue
                        words = [
                            WordToken(
                                word=str(getattr(w, "word", "")).strip(),
                                start=float(getattr(w, "start", 0.0)),
                                end=float(getattr(w, "end", 0.0)),
                                prob=float(getattr(w, "probability", 1.0)),
                            )
                            for w in (getattr(s, "words", None) or ())
                            if str(getattr(w, "word", "")).strip()
                        ]
                        seg_item: Dict[str, Any] = {
                            "index": idx,
                            "start_sec": round(float(getattr(s, "start", 0.0) or 0.0), 2),
                            "end_sec": round(float(getattr(s, "end", 0.0) or 0.0), 2),
                            "raw": txt,
                            "words": words,
                        }
                        s_lp = getattr(s, "avg_logprob", None)
                        if isinstance(s_lp, (int, float)) and not isinstance(s_lp, bool) and math.isfinite(float(s_lp)):
                            seg_item["avg_logprob"] = round(float(s_lp), 4)
                        raw_segments.append(seg_item)
                batched_done = True
            except Exception as exc:
                logger.warning("CT2 BatchedInferencePipeline failed (batch_size=%d); falling back to serial decode: %s", self.ct2_batch_size, exc)
                raw_segments = []

        if not batched_done:
            if audio_dur <= MAX_DIRECT_SEC:
                chunks = vad_chunk_audio(audio, vad_model=None)
            else:
                vad_model = self._get_vad()
                with self._vad_lock:
                    chunks = vad_chunk_audio(audio, vad_model=vad_model)
            for idx, (s_sec, e_sec) in enumerate(chunks):
                clip = audio[int(s_sec * SR) : int(e_sec * SR)]
                if len(clip) == 0:
                    continue
                rms = float(np.sqrt(np.mean(clip ** 2)))
                if len(clip) < int(0.1 * SR) and rms < 1e-4:
                    continue
                enc_local = getattr(loaded, "enc_local", None)
                capture_enc = (
                    enc_local is not None
                    and eff_beam >= 2
                    and loaded.backend in ("ct2", "ct2_base")
                    and len(clip) <= 30 * SR
                )
                nbest_alts: List[Dict[str, Any]] = []
                with loaded.decode_lock:
                    if enc_local is not None:
                        enc_local.last_avg_logprob = None
                    if capture_enc:
                        enc_local.active = True
                        enc_local.count = 0
                        enc_local.last = None
                    try:
                        raw_seg, words = self._transcribe_chunk_with_words(
                            loaded,
                            clip,
                            offset_sec=s_sec,
                            beam_size=eff_beam,
                            word_timestamps=word_timestamps,
                        )
                        cached_enc = (
                            enc_local.last
                            if (capture_enc and getattr(enc_local, "count", 0) == 1)
                            else None
                        )
                        seg_lp = getattr(enc_local, "last_avg_logprob", None) if enc_local is not None else None
                    finally:
                        if capture_enc:
                            enc_local.active = False
                            enc_local.last = None
                    # Compute N-best acoustic alternatives on low-confidence chunks (word prob OR avg_logprob fallback)
                    avg_conf = (sum(w.prob for w in words) / len(words)) if words else None
                    low_conf_trigger = (
                        (avg_conf is not None and avg_conf < 0.72)
                        or (avg_conf is None and isinstance(seg_lp, (int, float)) and seg_lp < -0.55)
                    )
                    try:
                        if low_conf_trigger and eff_beam >= 2 and loaded.backend in ("ct2", "ct2_base"):
                            raw_seg_low = raw_seg.strip().lower()
                            nbest_alts = [
                                a for a in self._extract_ct2_nbest(
                                    loaded,
                                    clip,
                                    beam_size=eff_beam,
                                    num_hypotheses=3,
                                    encoder_output=cached_enc,
                                )
                                if a["text"].strip().lower() != raw_seg_low
                            ]
                    finally:
                        cached_enc = None
                # Deduplicate boundary overlap if overlapping time window matches trailing tokens of previous segment
                if raw_segments and s_sec < raw_segments[-1]["end_sec"] and raw_seg.strip():
                    prev_toks = raw_segments[-1]["raw"].split()
                    cur_toks = raw_seg.split()
                    max_k = min(len(prev_toks), len(cur_toks), 12)
                    best_k = 0
                    for k in range(max_k, 1, -1):
                        p_tail = [re.sub(r"[^\w']", "", w.lower()) for w in prev_toks[-k:]]
                        c_head = [re.sub(r"[^\w']", "", w.lower()) for w in cur_toks[:k]]
                        if p_tail == c_head or SequenceMatcher(None, p_tail, c_head).ratio() >= 0.88:
                            best_k = k
                            break
                    if best_k > 0:
                        prev_end = float(raw_segments[-1]["end_sec"])
                        trimmed_toks = cur_toks[:best_k]
                        rem_toks = cur_toks[best_k:]
                        raw_seg = " ".join(rem_toks).strip()
                        if words:
                            words = _trim_overlap_words(words, trimmed_toks, rem_toks, prev_end)
                if not raw_seg:
                    continue
                seg_rec: Dict[str, Any] = {
                    "index": idx,
                    "start_sec": round(s_sec, 2),
                    "end_sec": round(e_sec, 2),
                    "raw": raw_seg,
                    "words": words,
                }
                if isinstance(seg_lp, (int, float)) and not isinstance(seg_lp, bool) and math.isfinite(float(seg_lp)):
                    seg_rec["avg_logprob"] = round(float(seg_lp), 4)
                if nbest_alts:
                    seg_rec["n_best"] = nbest_alts
                    n_best_segments.append({
                        "segment_index": idx,
                        "start_sec": round(s_sec, 2),
                        "end_sec": round(e_sec, 2),
                        "avg_word_conf": round(avg_conf, 3) if avg_conf is not None else None,
                        "avg_logprob": seg_rec.get("avg_logprob"),
                        "alternatives": nbest_alts,
                    })
                raw_segments.append(seg_rec)

        low_conf_spans: List[Dict[str, Any]] = []
        for seg in raw_segments:
            seg_words = seg.get("words") or ()
            if seg_words:
                for w in seg_words:
                    if float(getattr(w, "prob", 1.0)) < 0.60:
                        low_conf_spans.append({
                            "word": w.word,
                            "start_sec": round(w.start, 2),
                            "end_sec": round(w.end, 2),
                            "confidence": round(w.prob, 3),
                            "segment_index": seg["index"],
                        })
            else:
                seg_lp_val = seg.get("avg_logprob")
                if isinstance(seg_lp_val, (int, float)) and seg_lp_val < -0.55 and seg.get("raw"):
                    low_conf_spans.append({
                        "word": seg["raw"],
                        "start_sec": seg["start_sec"],
                        "end_sec": seg["end_sec"],
                        "confidence": round(float(math.exp(max(-10.0, min(0.0, float(seg_lp_val))))), 3),
                        "segment_index": seg["index"],
                        "scope": "segment",
                    })

        if apply_postprocess:
            pipe_out = process_asr_segments(
                raw_segments,
                rewrite_commands=rewrite_commands,
                normalize_dates=normalize_dates,
                date_style=loaded.date_style,
                name_case=loaded.name_case,
                apply_lexicon=apply_lexicon,
                collapse_spelled_header=True,
            )
            raw_text = pipe_out["raw_text"]
            clean_text = pipe_out["clean_text"]
            segments = pipe_out["segments"]
            audit_log = pipe_out["audit_log"]
            review_flags = pipe_out["review_flags"]
        else:
            raw_text = clean_ws(" ".join(seg["raw"] for seg in raw_segments if seg["raw"]))
            clean_text = raw_text
            segments = [
                {
                    "index": seg["index"],
                    "start_sec": seg["start_sec"],
                    "end_sec": seg["end_sec"],
                    "raw": seg["raw"],
                    "clean": seg["raw"],
                    "avg_word_conf": (
                        round(sum(w.prob for w in seg["words"]) / len(seg["words"]), 3) if seg["words"] else None
                    ),
                }
                for seg in raw_segments
            ]
            audit_log = []
            review_flags = []

        hdr = split_header(clean_text if apply_postprocess else raw_text)
        elapsed = round(time.time() - t0, 2)
        rtf = round(elapsed / audio_dur, 3) if audio_dur > 0 else 0.0

        return {
            "doctor_id": doctor_id,
            "resolved_model_id": resolved_model_id,
            "used_general_fallback": used_general_fallback,
            "backend": loaded.backend,
            "model_source": loaded.source,
            "device": loaded.device,
            "compute_type": loaded.compute_type,
            "audio_duration_sec": audio_dur,
            "processing_sec": elapsed,
            "realtime_factor": rtf,
            "num_chunks": len(segments),
            "raw_text": raw_text,
            "clean_text": clean_text,
            "header": {
                "found": hdr.found,
                "patient_name": hdr.name,
                "visit_date": hdr.date_raw or hdr.date,
                "visit_tag": hdr.tag,
            },
            "body_text": hdr.body if hdr.found else clean_text,
            "segments": segments,
            "audit_log": audit_log,
            "review_flags": review_flags,
            "low_conf_spans": low_conf_spans,
            "n_best_segments": n_best_segments,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Transcribe clinical audio using fine-tuned doctor model.")
    ap.add_argument("--audio", required=True, help="Path to audio file (.m4a, .wav, .mp3, .webm)")
    ap.add_argument("--doctor", default="DC-22248", help="Doctor ID")
    ap.add_argument("--models-root", default="models")
    ap.add_argument("--allow-base-fallback", action="store_true", help="Fallback to base turbo if local adapter missing")
    args = ap.parse_args()

    engine = TranscriberEngine(models_root=args.models_root)
    result = engine.transcribe_file(
        args.audio,
        doctor_id=args.doctor,
        allow_base_fallback=args.allow_base_fallback,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
