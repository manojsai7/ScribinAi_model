"""
ScribinAI Clinical Dictation Pipeline (Stages 1-7):
  1. ASR (US-English locked, word timestamps + confidence, no_repeat_ngram_size=5)
  2. Audit-logged filters (ghost phrases, cyclic loops, non-English segments)
  3. Idempotent pause-aware dictation command conversion
  4. Idempotent clinical number & spine-level normalization (C1-C2-C3, 6-7/10, 5-/5)
  5. Guarded offline medical lexicon correction (strict clinical safety)
  6. Prior-document lookup & PHI-minimized AWS Bedrock template structuring
  7. Faithfulness validation & template-faithful .docx rendering
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class WordToken:
    word: str
    start: float
    end: float
    prob: float = 1.0


@dataclass
class AuditEntry:
    stage: str
    action: str  # "dropped" | "replaced" | "flagged" | "resolved"
    reason: str
    original: str = ""
    replacement: str = ""
    segment_index: Optional[int] = None
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    confidence: Optional[float] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
