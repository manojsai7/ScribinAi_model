"""
pipeline/audio_probe.py: Fast header-only audio duration probing & duration-first lane routing.

Design notes:
  1. Probes duration via in-process PyAV (`av`) first, safe for both av<19 (`AV_TIME_BASE`)
     and av>=19 (`time_base`).
  2. Falls back to `ffprobe` (supports `.dss` / `dss_sp` natively) when PyAV is missing or
     returns no duration.
  3. Falls back to file-size threshold (`SCRIBIN_FAST_LANE_MAX_MB`, default 5 MB) only when
     header duration is unavailable (e.g., headerless browser `.webm` blobs).
  4. Never logs file contents or PHI.
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Tuple


def _get_fast_lane_max_sec() -> float:
    raw = os.environ.get("SCRIBIN_FAST_LANE_MAX_SEC", "300.0").strip()
    try:
        val = float(raw)
        return val if val > 0 else 300.0
    except ValueError:
        return 300.0


def _get_fast_lane_max_mb() -> float:
    raw = os.environ.get("SCRIBIN_FAST_LANE_MAX_MB", "5.0").strip()
    try:
        val = float(raw)
        return val if val > 0 else 5.0
    except ValueError:
        return 5.0


def _probe_with_pyav(audio_path: Path) -> Optional[float]:
    try:
        import av  # type: ignore
    except ImportError:
        return None

    try:
        time_base = int(getattr(av, "time_base", 0) or getattr(av, "AV_TIME_BASE", 1_000_000) or 1_000_000)
        with av.open(str(audio_path), mode="r") as container:
            dur = getattr(container, "duration", None)
            if dur is not None and dur > 0:
                sec = float(dur) / float(time_base)
                if math.isfinite(sec) and sec > 0:
                    return round(sec, 2)
            audio_streams = getattr(container.streams, "audio", ())
            if audio_streams:
                st = audio_streams[0]
                s_dur = getattr(st, "duration", None)
                s_tb = getattr(st, "time_base", None)
                if s_dur is not None and s_tb is not None and s_dur > 0:
                    sec = float(s_dur * s_tb)
                    if math.isfinite(sec) and sec > 0:
                        return round(sec, 2)
    except Exception:
        return None
    return None


def _probe_with_ffprobe(audio_path: Path, timeout_sec: float = 2.0) -> Optional[float]:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            return None
        out = (proc.stdout or "").strip()
        if not out or out.upper() == "N/A":
            return None
        sec = float(out)
        if math.isfinite(sec) and sec > 0:
            return round(sec, 2)
    except Exception:
        return None
    return None


def probe_audio_duration_sec(audio_path: str | Path) -> Optional[float]:
    """Return audio duration in seconds from container header metadata, or None if unavailable."""
    path = Path(audio_path)
    if not path.is_file():
        return None
    dur = _probe_with_pyav(path)
    if dur is not None:
        return dur
    return _probe_with_ffprobe(path)


def classify_lane(
    audio_path: str | Path,
    size_bytes: int,
    lane_hint: str = "auto",
    *,
    fast_max_sec: Optional[float] = None,
    fallback_max_mb: Optional[float] = None,
) -> Tuple[str, Optional[float], str]:
    """
    Classify an upload into ('fast' | 'long', duration_sec_or_None, reason).

    Precedence:
      1. Explicit caller hint ('fast' or 'long') when provided.
      2. Duration header probe: <= fast_max_sec (default 300s) -> 'fast', else 'long'.
      3. File-size fallback: <= fallback_max_mb (default 5 MB) -> 'fast', else 'long'.
    """
    hint = (lane_hint or "auto").strip().lower()
    dur = probe_audio_duration_sec(audio_path)
    if hint in ("fast", "long"):
        return hint, dur, "explicit_hint"

    max_sec = _get_fast_lane_max_sec() if fast_max_sec is None else float(fast_max_sec)
    if dur is not None and dur > 0:
        return ("fast" if dur <= max_sec else "long"), dur, "duration_probe"

    max_mb = _get_fast_lane_max_mb() if fallback_max_mb is None else float(fallback_max_mb)
    max_bytes = int(max_mb * 1024 * 1024)
    return ("fast" if int(size_bytes) <= max_bytes else "long"), None, "size_fallback"
