"""
pipeline/phi_vault.py: HIPAA Safe Harbor (18-identifier) Local PHI Scrubber,
TTL-Bounded Temporary Vault & Zero-PHI Structured Audit Logger.

Provides:
  - PhiSessionExpiredError: Fail-closed error raised when a session is missing or TTL-expired.
  - PhiAuditLogger: Thread-safe structured JSONL + in-memory audit logger that NEVER stores raw PHI.
  - PhiVault: Thread-safe session-scoped PHI tokenizer, recursive value redactor/rehydrator,
    error sanitizer, and automatic/explicit TTL purge manager.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AUDIT_LOG_PATH = _REPO_ROOT / "outputs" / "logs" / "phi_audit.jsonl"
DEFAULT_TTL_ENV_VAR = "SCRIBIN_PHI_VAULT_TTL_SEC"
DEFAULT_TTL_SEC = 3600.0

# Existing vault token pattern (used to avoid re-scanning tokens & detect unrehydrated leaks)
VAULT_TOKEN_RE = re.compile(
    r"\[(?:PATIENT_NAME|PATIENT_SURNAME|RECORD_ID|DOB|DOI|VISIT_DATE|"
    r"PERSON_\d+|DATE_\d+|AGE_90_PLUS_\d+|ADDRESS_\d+|LOC_\d+|ORG_\d+|ZIP_\d+|"
    r"PHONE_\d+|FAX_\d+|EMAIL_\d+|SSN_\d+|ID_\d+|URL_\d+|IP_\d+|BIOMETRIC_\d+)\]"
)


class PhiSessionExpiredError(RuntimeError):
    """Raised when attempting to use or rehydrate a missing or TTL-expired PHI vault session."""


def _resolve_default_ttl(default_ttl_sec: Optional[float]) -> float:
    if default_ttl_sec is not None:
        return float(default_ttl_sec)
    raw = os.environ.get(DEFAULT_TTL_ENV_VAR, "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return DEFAULT_TTL_SEC


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


# Safe scalar keys allowed in audit `meta` without transformation (validated to contain no raw PHI)
_ALLOWED_META_KEYS: Set[str] = {
    "model_id",
    "region",
    "template_id",
    "doctor_id",
    "attempt",
    "repair_pass",
    "token_count",
    "reason",
    "source",
    "mode",
    "status",
    "use_bedrock",
    "has_prior_docs",
    "session_active",
    "endpoint",
    "method",
    "status_code",
}

_FORBIDDEN_META_KEYS: Set[str] = {
    "text",
    "transcript",
    "cleaned_transcript",
    "redacted_transcript",
    "user_prompt",
    "system_prompt",
    "patient_name",
    "patient_meta",
    "header",
    "raw_value",
    "value",
    "orig",
    "original",
    "replacement",
    "repl_map",
    "token_to_value",
    "prior_doc",
    "content",
    "dob",
    "doi",
    "ssn",
    "phone",
    "email",
    "address",
}


class PhiAuditLogger:
    """Thread-safe structured JSONL audit logger strictly guaranteed never to emit raw PHI."""

    VALID_EVENTS: Set[str] = {
        "SESSION_CREATE",
        "REDACT",
        "BEDROCK_REQUEST",
        "BEDROCK_BLOCKED_PHI",
        "REHYDRATE",
        "PURGE_EXPIRED",
        "PURGE_EXPLICIT",
        "CLEAR_ALL",
        "API_REQUEST",
        "API_ACCESS_DENIED",
    }

    def __init__(
        self,
        log_path: Optional[Path | str] = DEFAULT_AUDIT_LOG_PATH,
        *,
        max_buffer: int = 1000,
        enable_file: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self.log_path: Optional[Path] = Path(log_path) if (log_path is not None and enable_file) else None
        self.max_buffer = max(1, int(max_buffer))
        self._buffer: List[Dict[str, Any]] = []

    def _sanitize_meta(self, meta: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if not meta or not isinstance(meta, dict):
            return {}
        clean: Dict[str, Any] = {}
        for k, v in meta.items():
            ks = str(k).strip()
            kl = ks.lower()
            if not ks or kl in _FORBIDDEN_META_KEYS:
                continue
            if isinstance(v, (bool, int, float)):
                clean[ks] = v
            elif isinstance(v, str):
                # Only allow short, non-PHI identifiers/labels in allowlisted keys or safe ASCII codes
                if kl in _ALLOWED_META_KEYS:
                    safe_s = re.sub(r"[\r\n\t]+", " ", v).strip()[:120]
                    # Scrub any incidental email/phone/SSN/date-like substring just in case
                    safe_s = _scrub_stateless_str(safe_s)
                    clean[ks] = safe_s
            elif isinstance(v, dict) and kl in ("category_counts", "counts"):
                clean[ks] = {
                    str(ck)[:40]: int(cv)
                    for ck, cv in v.items()
                    if isinstance(cv, (int, float))
                }
        return clean

    def log_event(
        self,
        event: str,
        session_id: str,
        *,
        category_counts: Optional[Dict[str, int]] = None,
        ttl_sec: Optional[float] = None,
        purged_count: int = 0,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        evt = str(event or "").strip().upper()
        if evt not in self.VALID_EVENTS:
            evt = re.sub(r"[^A-Z0-9_]", "_", evt) or "UNKNOWN"

        safe_counts: Dict[str, int] = {}
        if isinstance(category_counts, dict):
            for ck, cv in category_counts.items():
                key_s = re.sub(r"[^A-Za-z0-9_]", "_", str(ck or "").strip())[:40]
                if key_s:
                    try:
                        safe_counts[key_s] = int(cv)
                    except (TypeError, ValueError):
                        pass

        entry: Dict[str, Any] = {
            "ts_utc": _utc_iso_now(),
            "event": evt,
            "session_id": str(session_id or "")[:64],
            "category_counts": safe_counts,
            "ttl_sec": round(float(ttl_sec), 3) if ttl_sec is not None else None,
            "purged_count": int(purged_count),
            "meta": self._sanitize_meta(meta),
        }

        with self._lock:
            self._buffer.append(entry)
            if len(self._buffer) > self.max_buffer:
                self._buffer = self._buffer[-self.max_buffer :]
            if self.log_path is not None:
                try:
                    self.log_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.log_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                except OSError:
                    pass
        return entry

    def get_entries(self, *, event: Optional[str] = None, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            out = list(self._buffer)
        if event:
            ev_u = event.strip().upper()
            out = [e for e in out if e.get("event") == ev_u]
        if session_id:
            out = [e for e in out if e.get("session_id") == session_id]
        return out

    def clear_buffer(self) -> None:
        with self._lock:
            self._buffer.clear()


# ---------------------------------------------------------------------------
# Clinical Eponym / Noun Allowlist & Guard Patterns
# ---------------------------------------------------------------------------

_CLINICAL_ALLOWLIST_LOWER: Set[str] = {
    # Neuro/Ortho Eponyms
    "spurling", "spurlings", "hoffmann", "hoffmanns", "babinski", "chiari",
    "tinel", "tinels", "phalen", "phalens", "lasegue", "patrick", "faber",
    "kernig", "brudzinski", "romberg", "lhermitte", "mcmurray", "lachman",
    "hawkins", "neer", "trendelenburg", "waddell", "modic", "schmorl",
    "cobb", "meyerding", "frankel", "oswestry", "finkelstein", "allen",
    "adson", "roos", "bakody", "jackson", "foramen", "foraminal",
    "jackson-pratt", "hemovac", "bovie", "kerrison",
    # Vendors / Payers / Orgs explicitly non-local-PHI
    "medtronic", "stryker", "synthes", "depuy", "zimmer", "biomet",
    "globus", "nuvasive", "medicare", "medicaid", "tricare", "champva",
    "ama", "fda", "hipaa",
    # Clinical Acronyms & Section/Exam nouns
    "mri", "ct", "mra", "cta", "emg", "ncv", "prp", "heent", "perrla", "eomi",
    "acdf", "tdr", "alif", "plif", "tlif", "xlif", "olif", "rfa", "esi", "tfesi",
    "pmh", "psh", "hpi", "ros", "nkda", "nka", "copd", "gerd", "htn", "dm",
    "cad", "osa", "dvt", "pe", "bmi", "mmi", "ime", "fmla", "wc", "pt", "ot",
    "ekg", "ecg", "cbc", "cmp", "bmp", "inr", "ptt", "nsaid", "nsaids",
    # Common Medications
    "tylenol", "acetaminophen", "ibuprofen", "advil", "motrin", "celebrex",
    "celecoxib", "cymbalta", "duloxetine", "gabapentin", "neurontin", "lyrica",
    "pregabalin", "robaxin", "methocarbamol", "flexeril", "cyclobenzaprine",
    "percocet", "oxycodone", "norco", "hydrocodone", "tramadol", "ultram",
    "mobic", "meloxicam", "naproxen", "aleve", "prednisone", "medrol",
    "methylprednisolone", "aspirin", "tizanidine", "zanaflex", "baclofen",
    "diclofenac", "voltaren", "lidocaine", "marcaine", "bupivacaine",
    "depo-medrol", "kenalog", "triamcinolone", "rosuvastatin", "crestor",
    "lisinopril", "atorvastatin", "lipitor", "metformin", "omeprazole",
    "prilosec", "pantoprazole", "apixaban", "eliquis", "metoprolol", "xeomin",
    "botox", "ketoprofen", "morphine", "hydromorphone", "dilaudid",
    # Clinical / Document Headings & Common Nouns
    "spine", "surgeon", "cervical", "lumbar", "thoracic", "sacral", "normal",
    "general", "constitutional", "cardiovascular", "respiratory",
    "gastrointestinal", "genitourinary", "musculoskeletal", "neurologic",
    "neurological", "psychiatric", "hematologic", "endocrine", "integumentary",
    "followup", "follow-up", "evaluation", "consultation", "assessment",
    "impression", "diagnosis", "diagnoses", "treatment", "plan", "subjective",
    "objective", "medications", "allergies", "physical", "examination",
    "imaging", "radiology", "dear", "whom", "concern", "sincerely", "dictated",
    "proofread", "patient", "record", "date", "birth", "injury", "status", "pain",
    "workers", "compensation", "modified", "duty", "columna", "carolina",
    "connecticut", "new", "york", "final", "summary", "history", "office",
    "estimated", "future", "medical", "surgical", "telephone", "note",
    "bilateral", "left", "right", "anterior", "posterior", "lateral",
    "medial", "superior", "inferior", "proximal", "distal", "acute", "chronic",
    "mild", "moderate", "severe", "negative", "positive", "intact", "stable",
    "supple", "nontender", "normocephalic", "atraumatic", "afebrile",
    "he", "she", "his", "her", "him", "they", "their", "this", "that", "these",
    "those", "there", "here", "when", "where", "which", "while", "with", "from",
    "into", "after", "before", "during", "since", "until", "under", "above",
    "below", "between", "through", "without", "within", "about", "against",
    # Months & Days
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
}

_CLINICAL_EPONYM_CONTEXT_RE = re.compile(
    r"^(?:Spurling|Hoffmann|Babinski|Chiari|Tinel|Phalen|Lasegue|Patrick|FABER|"
    r"Kernig|Brudzinski|Romberg|Lhermitte|McMurray|Lachman|Hawkins|Neer|"
    r"Trendelenburg|Waddell|Modic|Schmorl|Cobb|Meyerding|Frankel|Oswestry|Finkelstein)(?:'s|s)?$",
    re.IGNORECASE,
)

# Header extraction regexes compatible with structurer.py + 4-part slash boundary awareness
_HEADER_EXTRACTION_RE: Dict[str, Tuple[re.Pattern[str], ...]] = {
    "patient_name": (
        re.compile(
            r"\bPatient\s+Name\s*:\s*([^\n]+?)(?=[ \t]+(?:Record\s*#|MRN|Date(?:\s+of\s+(?:Birth|Injury|Service|Visit))?\s*:|DOB\s*:|DOI\s*:)|(?<!\b[A-Za-z])(?<!\bJr)(?<!\bSr)(?<!\bSt)(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)\.(?=[ \t]*(?:\n|$|[A-Z0-9]))|\.(?=[ \t]*(?:\n|$|(?:Record\s*#|MRN|Date|DOB|DOI|Dear|Chief|History|Subjective|He|She|The|Patient)\b))|\n|$)",
            re.I,
        ),
        re.compile(
            r"\bPatient\s+Name\s+(?:is\s+)?([A-Z][A-Za-z'\-]+(?:[ \t]+(?:[A-Z]\.|[A-Z][A-Za-z'\-]+)){1,3}?)"
            r"(?=[ \t]*(?:,|;|\n|\.(?=[ \t]*(?:\n|$|[A-Z][a-z]+(?:[ \t]+[a-z]+|\s*:)))|\b(?:is\s+a|was|has|presents|Medical\s+Record|Medicare|Record\s*#|Record\s+Number|MRN|Date(?:\s+of)?|DOB|DOI|Chief\s+Complaint)\b))",
            re.I,
        ),
        re.compile(r"^\s*([A-Z][A-Za-z'\-]+),?\s+last\s+name\s+([A-Z][A-Za-z'\-]+)\b", re.I),
        re.compile(
            r"^\s*([A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+){1,3})\s*[.,;]?\s+"
            r"(?:Medical\s+Record|Record\s*#|MRN|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b",
            re.I,
        ),
    ),
    "record_number": (
        re.compile(r"\b(?:Medical\s+)?Record\s*(?:#|Number|No\.?)?\s*:\s*([A-Za-z0-9\-]{2,})", re.I),
        re.compile(
            r"\b(?:Medical\s+Record(?:\s*(?:#|Number|is))?|Record\s*(?:#|Number(?:\s+is)?|is)|MRN\s*(?:#|is)?|Medicare\s*(?:#|Number|is)?)\s*(\d{4,12})\b",
            re.I,
        ),
    ),
    "visit_date": (
        re.compile(
            r"(?<!of\s)\bDate\s*(?::|\bis\b)\s*(\d{1,2}[/-]\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})(?![/\d-])",
            re.I,
        ),
        re.compile(
            r"\btoday'?s\s+date(?:\s+is)?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})(?![/\d-])",
            re.I,
        ),
        re.compile(
            r"(?<!of\s)\b(?:Visit\s+Date|Date\s+of\s+(?:Service|Visit))(?:\s*(?::|\bis\b))?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})(?![/\d-])",
            re.I,
        ),
    ),
    "dob": (
        re.compile(
            r"\b(?:Date\s+of\s+Birth|DOB)\s*(?::|\bis\b)\s*(\d{1,2}[/-]\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})(?![/\d-])",
            re.I,
        ),
    ),
    "doi": (
        re.compile(
            r"\b(?:Date\s+of\s+Injury|DOI)\s*(?::|\bis\b)\s*(\d{1,2}[/-]\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})(?![/\d-])",
            re.I,
        ),
    ),
    "referred_by": (
        re.compile(
            r"\bReferred(?:\s+by)?(?:\s*:\s*|\s+put\s+)([A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+){0,4})(?=[,.;\n]|$)",
            re.I,
        ),
    ),
}

# ---------------------------------------------------------------------------
# 18 HIPAA Safe Harbor Identifier Patterns (Free Text)
# ---------------------------------------------------------------------------

_US_STATE_NAMES = (
    "AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|"
    "NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC|"
    "Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|"
    "Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|"
    "Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|"
    "Nevada|New\\s+Hampshire|New\\s+Jersey|New\\s+Mexico|New\\s+York|North\\s+Carolina|"
    "North\\s+Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode\\s+Island|South\\s+Carolina|"
    "South\\s+Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|West\\s+Virginia|"
    "Wisconsin|Wyoming"
)

_PAT_EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,24}\b")
_PAT_URL = re.compile(
    r"\b(?:https?://[^\s<>\"{}|\\^\[\]`]+|www\.[A-Za-z0-9.\-]+\.[A-Za-z]{2,24}(?:/[^\s<>\"{}|\\^\[\]`]*)?)\b",
    re.I,
)
_PAT_IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
_PAT_IPV6 = re.compile(
    r"(?<![A-Za-z0-9:])"
    r"(?:(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,7}:"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,6}:[0-9A-Fa-f]{1,4}"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,5}(?::[0-9A-Fa-f]{1,4}){1,2}"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,4}(?::[0-9A-Fa-f]{1,4}){1,3}"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,3}(?::[0-9A-Fa-f]{1,4}){1,4}"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,2}(?::[0-9A-Fa-f]{1,4}){1,5}"
    r"|[0-9A-Fa-f]{1,4}:(?::[0-9A-Fa-f]{1,4}){1,6}"
    r"|:(?::[0-9A-Fa-f]{1,4}){1,7}"
    r"|(?:[0-9A-Fa-f]{1,4}:){2,6}[0-9A-Fa-f]{1,4})"
    r"(?![A-Za-z0-9:])"
)
_PAT_SSN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_PAT_SSN_SEP = re.compile(r"(?<!\d)(?!000|666|9\d\d)(\d{3})([ .])(?!00)(\d{2})\2(?!0000)(\d{4})(?!\d)")
_PAT_SSN_LABELED = re.compile(r"\b(?:SSN|Social\s+Security(?:\s+Number)?)\s*(?:#|No\.?|is|:)?\s*(\d{9}|\d{3}[-\s.]\d{2}[-\s.]\d{4})\b", re.I)

_PAT_FAX = re.compile(
    r"\b(?:Fax|Facsimile)[ \t]*(?:#|No\.?|Number)?[ \t]*(?::|\bis\b)?[ \t]*((?:\+?1[-. \t]?)?(?:\(\d{3}\)[ \t]*|\d{3}[-. \t])\d{3}[-. \t]\d{4}|\+?1?\d{10})(?!\d)",
    re.I,
)
_PAT_PHONE = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[-. /\t]?)?(?:\(\d{3}\)[-. /\t]*|\d{3}[-. /\t])\d{3}[-. /\t]\d{4}(?:[ \t]*(?:ext\.?|x)[ \t]*\d{1,6})?(?!\d)",
    re.I,
)
_PAT_PHONE_LABELED_RAW = re.compile(
    r"\b(?:phone|ph|tel|telephone|cell|mobile|callback|call(?:\s+(?:back|at|me|him|her|the\s+office))?|reach(?:\s+(?:at|me|him|her))?|contact(?:\s+at)?)"
    r"[ \t]*(?:#|No\.?|Number)?[ \t]*(?::|\bis\b|\bat\b)?[ \t]*"
    r"(\+?\d{10,13}|\d{3}[-. /\t]\d{4})(?!\d)",
    re.I,
)
# (_PAT_RESIDUAL_PHI is defined below after _PAT_ID_MRN and all identifier regexes.)

# Dates: 4-part malformed dates, consistent-separator numeric dates, ISO dates, month-name dates, month+year
_PAT_DATE_4PART = re.compile(r"(?<![A-Za-z\d/-])\d{1,2}([/-])\d{1,2}\1\d{1,2}\1\d{2,4}(?![\d/-])")
_PAT_DATE_NUM = re.compile(r"(?<![A-Za-z\d/-])(\d{1,2})([/-])(\d{1,2})\2(\d{2,4})(?![A-Za-z\d/-])")
_PAT_DATE_DOT = re.compile(r"(?<![A-Za-z\d.])(\d{1,2})\.(\d{1,2})\.((?:19|20)\d{2})(?![A-Za-z\d.])")
_PAT_DATE_ISO = re.compile(r"(?<![A-Za-z\d-])(19\d{2}|20\d{2})-(\d{2})-(\d{2})(?![\d-])")
_PAT_DATE_MM_YYYY = re.compile(r"(?<![A-Za-z\d/-])(0?[1-9]|1[0-2])([/-])((?:19|20)\d{2})(?![\d/-])")
_PAT_DATE_MONTH = re.compile(
    r"\b(?:January|Jan|February|Feb|March|Mar|April|Apr|May|June|Jun|July|Jul|"
    r"August|Aug|September|Sept|Sep|October|Oct|November|Nov|December|Dec)\.?\s+"
    r"(\d{1,2})(?:st|nd|rd|th)?(?![/\d-])(?:(?:,\s*|\s+)((?:19|20)\d{2}))?\b",
    re.I,
)
_PAT_DATE_MONTH_YEAR = re.compile(
    r"\b(?:January|Jan|February|Feb|March|Mar|April|Apr|May|June|Jun|July|Jul|"
    r"August|Aug|September|Sept|Sep|October|Oct|November|Nov|December|Dec)\.?,?\s+(?:19|20)\d{2}\b",
    re.I,
)
_PAT_DATE_DMY = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(?:January|Jan|February|Feb|March|Mar|April|Apr|May|June|Jun|July|Jul|"
    r"August|Aug|September|Sept|Sep|October|Oct|November|Nov|December|Dec)\.?(?:,?\s+(?:19|20)\d{2})?\b",
    re.I,
)

# Ages >= 90 (numeric, terse clinical '92F'/'is 92', and spoken words)
_PAT_AGE_90_PLUS = re.compile(
    r"\b(?:(9\d|1[0-4]\d)[-\s]*(?:year[-\s]*old|y/?o|yo|yrs?\s+old)"
    r"|age(?:d)?\s+(?:of\s+)?(9\d|1[0-4]\d)"
    r"|(?:patient|he|she)\s+is\s+(9\d|1[0-4]\d)(?=[,.;\s]|$)"
    r"|(9\d|1[0-4]\d)\s*(?:F|M|female|male)(?=[,.;\s]|$)"
    r"|ninety(?:[-\s]+(?:one|two|three|four|five|six|seven|eight|nine))?[-\s]*(?:year[-\s]*old|yrs?\s+old|y/?o))\b",
    re.I,
)

# Geographic subdivisions (< state) — horizontal whitespace only so addresses never cross newlines or swallow 'Dr. Name'
_PAT_STREET_ADDR = re.compile(
    r"\b\d{1,6}[ \t]+(?:[NSEW]\.?[ \t]+)?(?:[A-Z0-9][A-Za-z0-9'\-]*[ \t]+){1,5}"
    r"(?i:Street|St\.?|Avenue|Ave\.?|Boulevard|Blvd\.?|Road|Rd\.?|Drive|Dr\.?(?![ \t]+[A-Z][A-Za-z'\-]+)|Lane|Ln\.?|"
    r"Court|Ct\.?|Circle|Cir\.?|Way|Parkway|Pkwy\.?|Place|Pl\.?|Terrace|Ter\.?|Trail|Trl\.?|"
    r"Highway|Hwy\.?|Pike|Square|Sq\.?)"
    r"(?:[ \t]*,?[ \t]*(?i:Suite|Ste\.?|Apt\.?|Apartment|Unit|Fl\.?|Floor|Bldg\.?|Building|#)[ \t]*[A-Za-z0-9\-]+)?(?=[ \t]|,|\.|\r|\n|$)"
)
_PAT_STREET_ADDR_LOWER = re.compile(
    r"\b\d{1,6}[ \t]+(?:[nswe]\.?[ \t]+)?(?:[a-z0-9][a-z0-9'\-]*[ \t]+){1,5}"
    r"(?:street|avenue|boulevard|road|drive|lane|court|parkway|terrace|trail|highway)"
    r"(?:[ \t]*,?[ \t]*(?:suite|ste\.?|apt\.?|apartment|unit|floor|bldg\.?|building|#)[ \t]*[a-z0-9\-]+)?(?=[ \t]|,|\.|\r|\n|$)",
    re.I,
)
_PAT_PO_BOX = re.compile(r"\bP\.?[ \t]*O\.?[ \t]*Box[ \t]+\d{1,10}\b", re.I)
_PAT_CITY_STATE = re.compile(
    rf"\b([A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+){{0,2}}),[ \t]*({_US_STATE_NAMES})\b"
)
_PAT_CITY_STATE_LOOSE = re.compile(
    rf"\b([A-Za-z]+(?:[ \t]+[A-Za-z]+){{0,2}}),[ \t]*({_US_STATE_NAMES})\b",
    re.I,
)
_PAT_COUNTY = re.compile(r"\b([A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+){0,2})[ \t]+County\b")
# Context-anchored ZIP codes ONLY (never bare 5-digit CPT codes like 22551, 63047)
_PAT_ZIP_STATE = re.compile(rf"(?:,?[ \t]+(?:{_US_STATE_NAMES})[ \t]+)(\d{{5}}(?:-\d{{4}})?)\b", re.I)
_PAT_ZIP_LABELED = re.compile(r"\bZIP[ \t]*(?:code)?[ \t]*(?::|\bis\b)?[ \t]*(\d{5}(?:-\d{4})?)\b", re.I)

# Healthcare facilities / imaging centers / orgs
_PAT_ORG_FACILITY = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9'&.\-]+(?:[ \t]+[A-Z][A-Za-z0-9'&.\-]+){0,4})[ \t]+"
    r"(?:Hospital|Medical[ \t]+Center|Surgery[ \t]+Center|Surgical[ \t]+Center|Spine[ \t]+Center|"
    r"Pain[ \t]+Center|Health[ \t]+Center|Care[ \t]+Center|Outpatient[ \t]+Center|Treatment[ \t]+Center|"
    r"Neuroscience[ \t]+Center|Orthop(?:a)?edic[ \t]+Center|Imaging(?:[ \t]+Center)?|"
    r"Diagnostic[ \t]+Center|Radiology|Clinic|Institute|Health[ \t]+System|Healthcare|"
    r"Orthopaedics|Orthopedics|Neurosurgery|MRI(?:[ \t]+Center)?|Rehab(?:ilitation)?(?:[ \t]+Center)?)\b"
)

# Identifiers (#8, #9, #10, #11, #12, #13, #16, #17, #18)
_PAT_ID_MRN = re.compile(
    r"\b(?:MRN|Medical[ \t]+Record(?:[ \t]*(?:#|No\.?|Number))?|Med\.?[ \t]+Rec\.?(?:[ \t]*(?:#|No\.?|Number))?|"
    r"Record[ \t]*(?:#|No\.?|Number)|Rec\.?[ \t]*(?:#|No\.?|Number)|"
    r"Chart[ \t]*(?:#|No\.?|Number)|Medicare[ \t]*(?:#|ID|No\.?|Number)?)[ \t]*(?::|\bis\b)?[ \t]*([A-Za-z0-9\-]{4,20})\b",
    re.I,
)
_PAT_ID_PLAN = re.compile(
    r"\b(?:Policy|Member[ \t]+ID|Subscriber[ \t]+ID|Beneficiary(?:[ \t]+ID)?|MBI|Medicaid|Group|Insurance[ \t]+ID|Plan[ \t]+ID|"
    r"(?:Aetna|Cigna|UHC|Humana|Anthem|Blue[ \t]+Cross|BCBS)[ \t]+(?:ID|Member(?:[ \t]+ID)?|Policy))"
    r"[ \t]*(?:#|No\.?|Number)?[ \t]*(?::|\bis\b)?[ \t]*([A-Za-z0-9\-]{4,24})\b",
    re.I,
)
_PAT_ID_ACCT = re.compile(
    r"\b(?:Account|Acct\.?|Billing|Encounter|Invoice|FIN|HAR)[ \t]*(?:#|No\.?|Number|ID)?[ \t]*(?::|\bis\b)?[ \t]*([A-Za-z0-9\-]{4,24})\b",
    re.I,
)
_PAT_ID_LICENSE = re.compile(
    r"\b(?:Driver'?s?[ \t]+License|Medical[ \t]+License|License|DL|Passport|State[ \t]+ID|Bar|Certificate|Cert\.?|DEA|NPI)"
    r"[ \t]*(?:#|No\.?|Number)?[ \t]*(?::|\bis\b)?[ \t]*([A-Za-z0-9\-]{4,20})\b",
    re.I,
)
_PAT_ID_VIN = re.compile(
    r"\bVIN[ \t]*(?:#|No\.?|Number)?[ \t]*(?::|\bis\b)?[ \t]*([A-HJ-NPR-Z0-9]{11,17})\b",
    re.I,
)
_PAT_ID_VIN_BARE = re.compile(r"\b(?=[A-HJ-NPR-Z0-9]*[A-HJ-NPR-Z])(?=[A-HJ-NPR-Z0-9]*\d)[A-HJ-NPR-Z0-9]{17}\b")
_PAT_ID_PLATE = re.compile(
    r"\b(?:License[ \t]+Plate|Vehicle[ \t]+Plate|Tag|Plate)[ \t]*(?:#|No\.?|Number)?[ \t]*(?::|\bis\b)?[ \t]*([A-Za-z0-9\-]{4,10})\b",
    re.I,
)
_PAT_ID_DEVICE = re.compile(
    r"\b(?:Serial|UDI|Device[ \t]+ID|Implant(?:[ \t]+ID)?|Model|Catalog|Cat\.?|Lot)[ \t]*(?:#|No\.?|Number)?[ \t]*(?::|\bis\b)?[ \t]*([A-Za-z0-9\-]{4,30})\b",
    re.I,
)
_PAT_ID_OTHER = re.compile(
    r"\b(?:Claim|Case|Docket|Matter|File|Reference|Ref\.?|Prior[ \t]+Auth(?:orization)?|Auth(?:orization)?|"
    r"Workers'?[ \t]+Comp(?:ensation)?|WC|Accession|Order)[ \t]*(?:#|No\.?|Number|ID)[ \t]*(?::|\bis\b)?[ \t]*([A-Za-z0-9\-]{4,24})\b",
    re.I,
)
_PAT_BIOMETRIC = re.compile(
    r"\b(?:biometric[ \t]+)?(?:voiceprint|fingerprint|retinal[ \t]+scan|iris[ \t]+scan|palm[ \t]+print|biometric)"
    r"[ \t]+(?:ID|#|No\.?|Number|hash|token)[ \t]*(?::|\bis\b)?[ \t]*([A-Za-z0-9\-_]{4,32})\b",
    re.I,
)
_PAT_PHOTO_ID = re.compile(
    r"\b(?:photo(?:graph)?[ \t]*(?:ID|file)|headshot[ \t]*(?:ID|file))[ \t]*(?::|\bis\b)?[ \t]*([A-Za-z0-9._\-]{4,40})\b",
    re.I,
)

# Person Names (#1): credentials, titles, and context-anchored names (horizontal whitespace only)
_PERSON_NON_NAME_CAPS = (
    r"MRI|CT|MRA|CTA|EMG|NCV|PRP|CPT|Hospital|Clinic|Center|Medical|Surgical|Surgery|"
    r"Spine|Surgeon|Subjective|Objective|Assessment|Impression|Plan|Treatment|"
    r"Medications|Allergies|Physical|Imaging|Radiology"
)
_PAT_PERSON_CRED = re.compile(
    r"\b(?:Dr\.?[ \t]+)?[A-Z][A-Za-z'\-]+(?:[ \t]+[A-Z]\.?)?(?:[ \t]+(?:St\.[ \t]+[A-Z][A-Za-z'\-]+|[A-Z][A-Za-z'\-]+)){1,4},[ \t]*"
    r"(?:M\.?D\.?|D\.?O\.?|Ph\.?D\.?|PA-C|P\.A\.-C|NP|A\.?R\.?N\.?P\.?|D\.?P\.?M\.?|D\.?C\.?|FACS|F\.A\.C\.S\.?)\b"
)
_PAT_PERSON_DR = re.compile(
    rf"\bDr\.?[ \t]+[A-Z][A-Za-z'\-]+(?:[ \t]+[A-Z]\.?)?(?:[ \t]+(?!(?:{_PERSON_NON_NAME_CAPS})\b)(?:St\.[ \t]+[A-Z][A-Za-z'\-]+|[A-Z][A-Za-z'\-]+)){{0,4}}\b"
)
_PAT_PERSON_HONORIFIC = re.compile(
    rf"\b(?:Mr|Mrs|Ms|Mx|Miss)\.?[ \t]+((?:St\.[ \t]+[A-Z][A-Za-z'\-]+|[A-Z][A-Za-z'\-]+)(?:[ \t]+(?!(?:{_PERSON_NON_NAME_CAPS})\b)(?:St\.[ \t]+[A-Z][A-Za-z'\-]+|[A-Z][A-Za-z'\-]+)){{0,4}})\b"
)
_PAT_PERSON_HONORIFIC_LOWER = re.compile(
    r"\b(?:mr|mrs|ms|mx|miss)\.?[ \t]+([a-z][a-z'\-]{2,}(?:[ \t]+[a-z][a-z'\-]{2,}){0,2})\b",
    re.I,
)
_NON_PERSON_CONTEXT_WORDS: Set[str] = {
    "is", "was", "were", "are", "has", "had", "have", "present", "presented", "deceased",
    "living", "alive", "healthy", "works", "worked", "lives", "lived", "reports", "reported",
    "states", "stated", "denies", "denied", "died", "here", "with", "who", "at", "in", "on",
    "of", "to", "for", "from", "by", "not", "no", "none", "unknown", "unavailable", "involved",
    "positive", "negative", "history", "aware", "calling", "called", "accompanied", "picked",
    "drove", "brought", "helped", "spoke", "talked", "said", "and", "or", "that", "the", "a",
    "an", "also", "still", "will", "would", "can", "could", "may", "might", "did", "does", "do",
    "passed", "away", "same", "only", "one", "two", "three", "care", "physician", "provider",
    "office", "contact", "manager", "reviewed", "returned", "came", "went", "noted", "notes",
    "asks", "asked", "feels", "felt", "needs", "needed", "wants", "wanted", "takes", "took",
    "received", "underwent", "complained", "complains", "chart", "patient", "visit", "today",
    "yesterday", "last", "next", "now", "then", "very", "well", "better", "worse",
}
_PAT_PERSON_CONTEXT = re.compile(
    r"\b(?i:Referred(?:[ \t]+(?:by|to))?|Ref\.?[ \t]+by|PCP|Primary[ \t]+Care(?:[ \t]+(?:Physician|Provider))?|"
    r"Attorney|Adjuster|Case[ \t]+Manager|Spouse|Wife|Husband|Mother|Father|Daughter|Son|Caregiver|"
    r"Emergency[ \t]+Contact|Witness|Interpreter)(?:[ \t]*(?i::|\bis\b|\bwas\b))?[ \t]+"
    rf"([A-Z][A-Za-z'\-]+(?:[ \t]+[A-Z]\.?)?(?:[ \t]+(?!(?:{_PERSON_NON_NAME_CAPS})\b)(?:St\.[ \t]+[A-Z][A-Za-z'\-]+|[A-Z][A-Za-z'\-]+)){{0,4}})\b"
)
# Conservative bare-name detection after conversational verbs (Title-Case 2-3 word names) & strong lowercase labels
_PAT_PERSON_CONV_TITLE = re.compile(
    r"\b(?i:saw|spoke[ \t]+with|talked[ \t]+with|met[ \t]+with|accompanied[ \t]+by|referred[ \t]+to|called|emailed|texted)[ \t]+"
    rf"((?!(?:{_PERSON_NON_NAME_CAPS})\b)[A-Z][a-z'\-]+(?:[ \t]+(?!(?:{_PERSON_NON_NAME_CAPS})\b)[A-Z][a-z'\-]+){{1,2}})\b"
)
_PAT_PERSON_LABEL_LOWER = re.compile(
    r"\b(?:patient(?:'s)?[ \t]+name[ \t]+is|name[ \t]+is|spoke[ \t]+with|accompanied[ \t]+by)[ \t]+"
    rf"([a-z][a-z'\-]{{2,}}[ \t]+[a-z][a-z'\-]{{2,}})\b"
)

_PRESIDIO_ANALYZER = None
_PRESIDIO_INIT_DONE = False


def _find_presidio_person_phone_spans(text: str) -> List[Tuple[int, int, str]]:
    """Optional local-only Presidio NER hook (enabled ONLY when SCRIBIN_PHI_USE_PRESIDIO=true)."""
    global _PRESIDIO_ANALYZER, _PRESIDIO_INIT_DONE
    if os.environ.get("SCRIBIN_PHI_USE_PRESIDIO", "").strip().lower() not in ("1", "true", "yes"):
        return []
    if not _PRESIDIO_INIT_DONE:
        _PRESIDIO_INIT_DONE = True
        try:
            from presidio_analyzer import AnalyzerEngine  # type: ignore[import-not-found]
            _PRESIDIO_ANALYZER = AnalyzerEngine()
        except Exception:
            _PRESIDIO_ANALYZER = None
    if _PRESIDIO_ANALYZER is None:
        return []
    try:
        res = _PRESIDIO_ANALYZER.analyze(
            text=text,
            language="en",
            entities=["PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS", "US_SSN"],
        )
        return [(r.start, r.end, str(r.entity_type)) for r in res if getattr(r, "score", 0.0) >= 0.65]
    except Exception:
        return []


_PAT_RESIDUAL_PHI = (
    ("EMAIL", _PAT_EMAIL),
    ("SSN", _PAT_SSN),
    ("SSN", _PAT_SSN_SEP),
    ("SSN", _PAT_SSN_LABELED),
    ("PHONE", _PAT_PHONE),
    ("PHONE_LABELED", _PAT_PHONE_LABELED_RAW),
    ("FAX", _PAT_FAX),
    ("URL", _PAT_URL),
    ("IP", _PAT_IPV4),
    ("IPV6", _PAT_IPV6),
    ("MRN", _PAT_ID_MRN),
    ("VIN", _PAT_ID_VIN_BARE),
    ("OTHER_ID", _PAT_ID_OTHER),
)


def detect_residual_phi(text: str) -> List[str]:
    """Fail-closed check returning residual PHI category names if obvious unredacted identifiers remain."""
    if not text:
        return []
    hits: List[str] = []
    seen: Set[str] = set()
    for cat, pat in _PAT_RESIDUAL_PHI:
        if cat in seen:
            continue
        for m in pat.finditer(text):
            val = m.group(0)
            if VAULT_TOKEN_RE.fullmatch(val.strip()):
                continue
            hits.append(cat)
            seen.add(cat)
            break
    return hits

_ID_NON_VALUE_WORDS: Set[str] = {
    "number", "num", "code", "id", "none", "unknown", "pending", "missing", "active", "verified",
}


@dataclass(frozen=True)
class _SpanCandidate:
    start: int
    end: int
    category: str
    token_prefix: str
    fixed_token: Optional[str]
    raw_value: str
    priority: int  # Higher wins on equal/overlapping span


_GENERIC_FACILITY_WORDS: Set[str] = {
    "physical", "therapy", "pain", "outpatient", "primary", "urgent", "care",
    "follow-up", "followup", "spine", "medical", "surgical", "surgery",
    "diagnostic", "imaging", "radiology", "rehab", "rehabilitation", "clinic",
    "center", "hospital", "institute", "health", "system", "healthcare",
    "orthopedic", "orthopaedic", "orthopaedics", "orthopedics", "neurosurgery",
    "neuroscience", "treatment", "mri", "associates", "group", "partners",
}


def _is_clinical_allowlisted(phrase: str) -> bool:
    s = (phrase or "").strip()
    if not s:
        return True
    if _CLINICAL_EPONYM_CONTEXT_RE.match(s):
        return True
    words = [w.strip(".,;:!?()'\"") for w in s.split() if w.strip(".,;:!?()'\"")]
    if not words:
        return True
    if all(w.lower() in _CLINICAL_ALLOWLIST_LOWER for w in words):
        return True
    return False


def _is_generic_facility(phrase: str) -> bool:
    words = [w.strip(".,;:!?()'\"") for w in (phrase or "").split() if w.strip(".,;:!?()'\"")]
    if not words:
        return True
    return all(w.lower() in _GENERIC_FACILITY_WORDS or w.lower() in _CLINICAL_ALLOWLIST_LOWER for w in words)


def _extract_surname(full_name: str) -> str:
    tokens = [t.strip(",;") for t in (full_name or "").split() if t.strip(",;")]
    suffixes = {"jr", "sr", "ii", "iii", "iv", "v", "md", "do", "phd", "facs", "np", "pa-c"}
    while tokens and tokens[-1].lower().replace(".", "") in suffixes:
        tokens.pop()
    if len(tokens) >= 2:
        particles = {"de", "del", "della", "di", "da", "la", "las", "los", "le", "van", "von", "der", "den", "ter", "st"}
        start_idx = len(tokens) - 1
        while start_idx - 1 >= 1 and tokens[start_idx - 1].lower().rstrip(".") in particles:
            start_idx -= 1
        return " ".join(tokens[start_idx:]).rstrip(".")
    return ""


def _extract_firstname(full_name: str) -> str:
    tokens = [t.strip(".,;") for t in (full_name or "").split() if t.strip(".,;")]
    if len(tokens) >= 2:
        return tokens[0]
    return ""


def _expand_preserved_names(preserve_names: Optional[Iterable[str]], patient_surname: str = "") -> Set[str]:
    out: Set[str] = set()
    if not preserve_names:
        return out
    cred_tail_re = re.compile(
        r",?\s*\b(?:M\.?D\.?|D\.?O\.?|Ph\.?D\.?|PA-C|P\.A\.-C|NP|A\.?R\.?N\.?P\.?|D\.?P\.?M\.?|D\.?C\.?|FACS|F\.A\.C\.S\.?)\b\.?",
        re.I,
    )
    pat_low_sur = patient_surname.strip().lower()
    for raw in preserve_names:
        s = " ".join(str(raw or "").split()).strip()
        if not s:
            continue
        out.add(s)
        no_cred = cred_tail_re.sub("", s).strip(" ,.")
        if no_cred:
            out.add(no_cred)
            parts = no_cred.split()
            if len(parts) >= 2:
                # Also add First + Last without middle initial
                out.add(f"{parts[0]} {parts[-1]}")
                sur = parts[-1].strip(".,")
                if sur and sur.lower() != pat_low_sur and len(sur) >= 3:
                    out.add(f"Dr. {sur}")
                    out.add(f"Dr {sur}")
    return out


def _find_preserved_ranges(text: str, preserved_forms: Set[str]) -> List[Tuple[int, int]]:
    ranges: List[Tuple[int, int]] = []
    if not text or not preserved_forms:
        return ranges
    for pf in sorted(preserved_forms, key=len, reverse=True):
        if len(pf) < 3:
            continue
        for m in re.finditer(rf"(?<!\w){re.escape(pf)}(?!\w)", text, re.I):
            ranges.append((m.start(), m.end()))
    return ranges


def _overlaps_any(start: int, end: int, ranges: List[Tuple[int, int]]) -> bool:
    return any(not (end <= rs or start >= re_) for rs, re_ in ranges)


def _token_ranges(text: str) -> List[Tuple[int, int]]:
    return [(m.start(), m.end()) for m in VAULT_TOKEN_RE.finditer(text or "")]


def _extract_bare_person_cores(surface_name: str) -> List[str]:
    """Extract bare 'First [M.] Last' and surname cores from honorific/credentialed names."""
    s = " ".join((surface_name or "").split()).strip()
    if not s:
        return []
    s = re.sub(r"^(?:Dr|Mr|Mrs|Ms|Mx|Miss)\.?\s+", "", s, flags=re.I)
    s = re.sub(
        r",?\s*\b(?:M\.?D\.?|D\.?O\.?|Ph\.?D\.?|PA-C|P\.A\.-C|NP|A\.?R\.?N\.?P\.?|D\.?P\.?M\.?|D\.?C\.?|FACS|F\.A\.C\.S\.?)\b\.?",
        "",
        s,
        flags=re.I,
    ).strip(" ,.")
    parts = [p for p in s.split() if p]
    if not parts:
        return []
    if len(parts) == 1:
        tok = parts[0].strip(".,;")
        if len(tok) >= 3 and not _is_clinical_allowlisted(tok):
            return [tok]
        return []
    cores: List[str] = []
    seen_low: Set[str] = set()

    def _push(val: str) -> None:
        v = val.strip(" ,.")
        if len(v) >= 3 and v.lower() not in seen_low and not _is_clinical_allowlisted(v):
            seen_low.add(v.lower())
            cores.append(v)

    _push(s)
    if len(parts) == 3 and len(parts[1].rstrip(".")) == 1:
        _push(f"{parts[0]} {parts[2]}")
    sur = _extract_surname(s)
    if sur:
        _push(sur)
    return cores


def _collect_safe_harbor_spans(
    text: str,
    *,
    patient_meta: Optional[Dict[str, str]] = None,
    preserved_forms: Optional[Set[str]] = None,
    known_value_to_token: Optional[Dict[str, str]] = None,
    deferred_person_names: Optional[Set[str]] = None,
) -> Tuple[List[_SpanCandidate], Dict[str, str]]:
    """Detect all 18 HIPAA Safe Harbor identifiers + backward-compatible header fields."""
    t = text or ""
    existing_tok_ranges = _token_ranges(t)

    # 1. Extract header metadata compatible with structurer.extract_and_redact_phi
    meta: Dict[str, str] = {
        "patient_name": "",
        "record_number": "",
        "visit_date": "",
        "dob": "",
        "doi": "",
        "referred_by": "",
    }
    asr_found: Dict[str, str] = {}
    for k, patterns in _HEADER_EXTRACTION_RE.items():
        for pat in patterns:
            m = pat.search(t)
            if m:
                if k == "patient_name" and m.lastindex and m.lastindex >= 2:
                    raw_nm = f"{m.group(1).strip()} {m.group(2).strip()}"
                else:
                    raw_nm = m.group(1).strip().rstrip(".,;")
                if k == "patient_name":
                    bad_words = {"the", "patient", "this", "is", "was", "has", "had", "reports", "returns", "comes"}
                    if any(w.lower() in bad_words for w in raw_nm.split()):
                        continue
                asr_found[k] = raw_nm
                break

    for k in meta:
        if patient_meta and patient_meta.get(k):
            meta[k] = str(patient_meta[k]).strip()
        elif asr_found.get(k):
            val = asr_found[k]
            if k in ("visit_date", "dob", "doi") and not re.match(r"^\d{1,2}[/-]\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$", val):
                val = re.sub(r"(\d{1,2})-(\d{1,2})-(\d{2,4})", r"\1/\2/\3", val)
            meta[k] = val

    if patient_meta:
        for k, v in patient_meta.items():
            if k not in meta and str(v or "").strip():
                meta[k] = str(v).strip()

    pat_name_val = meta.get("patient_name", "")
    pat_surname = _extract_surname(pat_name_val)
    pat_firstname = _extract_firstname(pat_name_val)
    preserved_all = _expand_preserved_names(preserved_forms, patient_surname=pat_surname)
    preserved_ranges = _find_preserved_ranges(t, preserved_all)

    candidates: List[_SpanCandidate] = []

    def _add(start: int, end: int, category: str, token_prefix: str, fixed_token: Optional[str], priority: int) -> None:
        if end <= start:
            return
        if _overlaps_any(start, end, existing_tok_ranges):
            return
        raw_val = t[start:end]
        if not raw_val.strip():
            return
        if category in ("NAME", "PERSON", "PATIENT_SURNAME", "ORG", "LOC") and _overlaps_any(start, end, preserved_ranges):
            return
        candidates.append(_SpanCandidate(start, end, category, token_prefix, fixed_token, raw_val, priority))

    # 2. Explicit known session values (deterministic reuse across calls, case-insensitive for alphabetic values)
    if known_value_to_token:
        for kv, ktok in sorted(known_value_to_token.items(), key=lambda x: len(x[0]), reverse=True):
            if len(kv) < 3 or _is_clinical_allowlisted(kv):
                continue
            use_wb = bool(re.match(r"^[A-Za-z0-9]", kv) and re.search(r"[A-Za-z0-9]$", kv))
            pat_str = rf"\b{re.escape(kv)}\b" if use_wb else re.escape(kv)
            re_flags = re.IGNORECASE if re.search(r"[A-Za-z]", kv) else 0
            for m in re.finditer(pat_str, t, flags=re_flags):
                if _overlaps_any(m.start(), m.end(), preserved_ranges):
                    continue
                _add(m.start(), m.end(), "REUSED", ktok.strip("[]").split("_")[0], ktok, priority=95)

    # Deferred bare person names registered from prior honorific/credentialed mentions in this session
    if deferred_person_names:
        for dn in sorted(deferred_person_names, key=len, reverse=True):
            if len(dn) < 3 or _is_clinical_allowlisted(dn):
                continue
            for m in re.finditer(rf"\b{re.escape(dn)}\b", t, flags=re.IGNORECASE):
                if _overlaps_any(m.start(), m.end(), preserved_ranges):
                    continue
                _add(m.start(), m.end(), "PERSON", "PERSON", None, priority=79)

    # 3. Primary Header Fields (backward-compatible tokens)
    def _add_header_field(key: str, fixed_tok: str, cat: str, word_boundary: bool, priority: int) -> None:
        seen_vals: Set[str] = set()
        for raw_v in (meta.get(key, ""), asr_found.get(key, "")):
            if not raw_v or raw_v in seen_vals:
                continue
            seen_vals.add(raw_v)
            pat = rf"\b{re.escape(raw_v)}\b" if word_boundary else re.escape(raw_v)
            for m in re.finditer(pat, t, flags=re.IGNORECASE):
                _add(m.start(), m.end(), cat, fixed_tok.strip("[]"), fixed_tok, priority=priority)

    _add_header_field("patient_name", "[PATIENT_NAME]", "NAME", word_boundary=False, priority=100)
    _add_header_field("record_number", "[RECORD_ID]", "MRN", word_boundary=True, priority=100)
    _add_header_field("dob", "[DOB]", "DATE", word_boundary=False, priority=100)
    _add_header_field("doi", "[DOI]", "DATE", word_boundary=False, priority=100)
    _add_header_field("visit_date", "[VISIT_DATE]", "DATE", word_boundary=False, priority=99)

    # Distinct [PATIENT_SURNAME] for surname-only occurrences (e.g., "Dear Mr. Ortiz:", "Dear Mr. Li:", "Dear Ms. May:")
    if pat_surname:
        for m in re.finditer(rf"\b(?:Mr|Mrs|Ms|Mx|Miss)\.?\s+({re.escape(pat_surname)})\b", t, flags=re.IGNORECASE):
            _add(m.start(1), m.end(1), "PATIENT_SURNAME", "PATIENT_SURNAME", "[PATIENT_SURNAME]", priority=86)
        if len(pat_surname) >= 3 and not _is_clinical_allowlisted(pat_surname):
            for m in re.finditer(rf"\b{re.escape(pat_surname)}\b", t, flags=re.IGNORECASE):
                _add(m.start(), m.end(), "PATIENT_SURNAME", "PATIENT_SURNAME", "[PATIENT_SURNAME]", priority=85)

    # First-name-only occurrences if not a common clinical/English word (case-insensitive for ASR)
    if pat_firstname and len(pat_firstname) >= 3 and pat_firstname.lower() not in _CLINICAL_ALLOWLIST_LOWER:
        for m in re.finditer(rf"\b{re.escape(pat_firstname)}\b", t, flags=re.IGNORECASE):
            _add(m.start(), m.end(), "NAME", "PERSON", None, priority=78)

    # 4. Electronic identifiers (#6 Email, #14 URL, #15 IP)
    for m in _PAT_EMAIL.finditer(t):
        _add(m.start(), m.end(), "EMAIL", "EMAIL", None, priority=92)
    for m in _PAT_URL.finditer(t):
        _add(m.start(), m.end(), "URL", "URL", None, priority=90)
    for m in _PAT_IPV4.finditer(t):
        _add(m.start(), m.end(), "IP", "IP", None, priority=88)
    for m in _PAT_IPV6.finditer(t):
        _add(m.start(), m.end(), "IP", "IP", None, priority=88)

    # 5. SSN (#7)
    for m in _PAT_SSN.finditer(t):
        _add(m.start(), m.end(), "SSN", "SSN", None, priority=93)
    for m in _PAT_SSN_SEP.finditer(t):
        _add(m.start(), m.end(), "SSN", "SSN", None, priority=93)
    for m in _PAT_SSN_LABELED.finditer(t):
        _add(m.start(1), m.end(1), "SSN", "SSN", None, priority=93)

    # 6. Fax (#5) & Telephone (#4)
    for m in _PAT_FAX.finditer(t):
        _add(m.start(1), m.end(1), "FAX", "FAX", None, priority=91)
    for m in _PAT_PHONE.finditer(t):
        _add(m.start(), m.end(), "PHONE", "PHONE", None, priority=87)
    for m in _PAT_PHONE_LABELED_RAW.finditer(t):
        _add(m.start(1), m.end(1), "PHONE", "PHONE", None, priority=88)

    # 7. Dates (#3) & Ages >= 90
    for m in _PAT_DATE_4PART.finditer(t):
        _add(m.start(), m.end(), "DATE", "DATE", None, priority=89)
    for m in _PAT_DATE_ISO.finditer(t):
        yr, mo, da = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= da <= 31:
            _add(m.start(), m.end(), "DATE", "DATE", None, priority=86)
    for m in _PAT_DATE_NUM.finditer(t):
        full_s = m.group(0)
        # Guard clinical pain/strength scores (6-7/10, 5-/5) & spine codes
        if re.fullmatch(r"\d+(?:-\d+)?/10|[0-5][+-]?/5", full_s):
            continue
        mo, da = int(m.group(1)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= da <= 31:
            _add(m.start(), m.end(), "DATE", "DATE", None, priority=84)
    for m in _PAT_DATE_DOT.finditer(t):
        mo, da = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12 and 1 <= da <= 31:
            _add(m.start(), m.end(), "DATE", "DATE", None, priority=84)
    for m in _PAT_DATE_MONTH.finditer(t):
        da = int(m.group(1))
        if 1 <= da <= 31:
            _add(m.start(), m.end(), "DATE", "DATE", None, priority=84)
    for m in _PAT_DATE_MONTH_YEAR.finditer(t):
        _add(m.start(), m.end(), "DATE", "DATE", None, priority=83)
    for m in _PAT_DATE_MM_YYYY.finditer(t):
        _add(m.start(), m.end(), "DATE", "DATE", None, priority=83)
    for m in _PAT_DATE_DMY.finditer(t):
        da = int(m.group(1))
        if 1 <= da <= 31:
            _add(m.start(), m.end(), "DATE", "DATE", None, priority=84)
    for m in _PAT_AGE_90_PLUS.finditer(t):
        _add(m.start(), m.end(), "AGE_90_PLUS", "AGE_90_PLUS", None, priority=83)

    # 8. Geographic Subdivisions (#2) & Facility/Org names
    for m in _PAT_STREET_ADDR.finditer(t):
        _add(m.start(), m.end(), "ADDRESS", "ADDRESS", None, priority=86)
    for m in _PAT_STREET_ADDR_LOWER.finditer(t):
        _add(m.start(), m.end(), "ADDRESS", "ADDRESS", None, priority=85)
    for m in _PAT_PO_BOX.finditer(t):
        _add(m.start(), m.end(), "ADDRESS", "ADDRESS", None, priority=86)
    for m in _PAT_ZIP_STATE.finditer(t):
        _add(m.start(1), m.end(1), "ZIP", "ZIP", None, priority=88)
    for m in _PAT_ZIP_LABELED.finditer(t):
        _add(m.start(1), m.end(1), "ZIP", "ZIP", None, priority=88)
    for m in _PAT_CITY_STATE.finditer(t):
        city = m.group(1).strip()
        if not _is_clinical_allowlisted(city):
            _add(m.start(), m.end(), "LOC", "LOC", None, priority=82)
    for m in _PAT_CITY_STATE_LOOSE.finditer(t):
        city = m.group(1).strip()
        if not _is_clinical_allowlisted(city):
            # Avoid matching generic leading verbs/stopwords before a state name when lowercase
            if all(w.lower() not in _NON_PERSON_CONTEXT_WORDS for w in city.split()):
                _add(m.start(), m.end(), "LOC", "LOC", None, priority=81)
    for m in _PAT_COUNTY.finditer(t):
        cnty = m.group(1).strip()
        if not _is_clinical_allowlisted(cnty):
            _add(m.start(), m.end(), "LOC", "LOC", None, priority=81)
    for m in _PAT_ORG_FACILITY.finditer(t):
        org_txt = m.group(0).strip()
        if not _is_generic_facility(org_txt):
            _add(m.start(), m.end(), "ORG", "ORG", None, priority=82)

    # 9. Remaining Safe Harbor Identifiers (#8-#13, #16-#18)
    id_specs = (
        (_PAT_ID_MRN, "MRN", "ID", 83),
        (_PAT_ID_PLAN, "HEALTH_PLAN_ID", "ID", 83),
        (_PAT_ID_ACCT, "ACCOUNT_ID", "ID", 83),
        (_PAT_ID_LICENSE, "LICENSE_ID", "ID", 83),
        (_PAT_ID_VIN, "VEHICLE_ID", "ID", 83),
        (_PAT_ID_PLATE, "VEHICLE_ID", "ID", 83),
        (_PAT_ID_DEVICE, "DEVICE_ID", "ID", 83),
        (_PAT_ID_OTHER, "OTHER_ID", "ID", 83),
        (_PAT_BIOMETRIC, "BIOMETRIC", "BIOMETRIC", 84),
        (_PAT_PHOTO_ID, "PHOTO_ID", "ID", 82),
    )
    for m in _PAT_ID_VIN_BARE.finditer(t):
        _add(m.start(), m.end(), "VEHICLE_ID", "ID", None, priority=83)
    for pat, cat, tok_pref, prio in id_specs:
        for m in pat.finditer(t):
            val = m.group(1).strip()
            if val.lower() in _ID_NON_VALUE_WORDS or len(val) < 4:
                continue
            _add(m.start(1), m.end(1), cat, tok_pref, None, priority=prio)

    # 10. Names (#1): Providers with credentials, Dr. X, Mr./Ms. Surname/Name, Context-anchored
    step10_start = len(candidates)
    for m in _PAT_PERSON_CRED.finditer(t):
        cand_s = m.group(0).strip()
        if not _is_clinical_allowlisted(cand_s):
            _add(m.start(), m.end(), "PERSON", "PERSON", None, priority=86)
    for m in _PAT_PERSON_DR.finditer(t):
        cand_s = m.group(0).strip()
        tail_name = re.sub(r"^Dr\.?\s+", "", cand_s, flags=re.I)
        if not _is_clinical_allowlisted(tail_name):
            _add(m.start(), m.end(), "PERSON", "PERSON", None, priority=80)
    for m in _PAT_PERSON_HONORIFIC.finditer(t):
        name_part = m.group(1).strip()
        if pat_surname and name_part.lower() == pat_surname.lower():
            # Already handled as [PATIENT_SURNAME]
            continue
        if not _is_clinical_allowlisted(name_part):
            _add(m.start(1), m.end(1), "PERSON", "PERSON", None, priority=79)
    for m in _PAT_PERSON_HONORIFIC_LOWER.finditer(t):
        raw_np = m.group(1)
        # Keep only leading non-stopword/non-allowlisted tokens (prevents "mr. ortiz reviewed the" over-capture)
        kept: List[str] = []
        for tok in raw_np.split():
            tl = tok.lower().strip(".,;:")
            if tl in _NON_PERSON_CONTEXT_WORDS or _is_clinical_allowlisted(tl):
                break
            kept.append(tok)
        if not kept:
            continue
        name_part = " ".join(kept)
        if pat_surname and name_part.lower() == pat_surname.lower():
            continue
        end_pos = m.start(1) + len(name_part)
        if not _is_clinical_allowlisted(name_part):
            _add(m.start(1), end_pos, "PERSON", "PERSON", None, priority=78)
    for m in _PAT_PERSON_CONTEXT.finditer(t):
        name_part = m.group(1).strip()
        toks = name_part.split()
        # Allow 1-word names (e.g. "wife Maria") while filtering common verbs/status words
        if len(toks) == 1 and (len(toks[0]) < 3 or toks[0].lower() in _NON_PERSON_CONTEXT_WORDS):
            continue
        if not _is_clinical_allowlisted(name_part):
            _add(m.start(1), m.end(1), "PERSON", "PERSON", None, priority=79)
    for m in _PAT_PERSON_CONV_TITLE.finditer(t):
        # Enforce actual Title-Case tokens in matched slice (regex uses IGNORECASE for verb only)
        raw_np = m.group(1).strip()
        toks = raw_np.split()
        if len(toks) >= 2 and all(tok[0].isupper() and tok[1:].islower() for tok in toks if len(tok) >= 2):
            if not _is_clinical_allowlisted(raw_np):
                _add(m.start(1), m.end(1), "PERSON", "PERSON", None, priority=77)
    for m in _PAT_PERSON_LABEL_LOWER.finditer(t):
        raw_np = m.group(1).strip()
        if not _is_clinical_allowlisted(raw_np):
            _add(m.start(1), m.end(1), "PERSON", "PERSON", None, priority=77)
    for p_start, p_end, p_ent in _find_presidio_person_phone_spans(t):
        raw_p = t[p_start:p_end].strip()
        if p_ent == "PERSON" and _is_clinical_allowlisted(raw_p):
            continue
        pref = "PHONE" if "PHONE" in p_ent else ("EMAIL" if "EMAIL" in p_ent else ("SSN" if "SSN" in p_ent else "PERSON"))
        _add(p_start, p_end, pref, pref, None, priority=76)

    # Same-call bare person core propagation (e.g. "Dr. Marcus Vance" -> later bare "Marcus Vance", "Dr. Vance" -> "Vance")
    seen_cores: Set[str] = {dn.lower() for dn in (deferred_person_names or ())}
    same_call_cores: List[str] = []
    for c in candidates[step10_start:]:
        if c.category != "PERSON":
            continue
        for core in _extract_bare_person_cores(c.raw_value):
            if len(core) >= 3 and core.lower() not in seen_cores and not _is_clinical_allowlisted(core):
                seen_cores.add(core.lower())
                same_call_cores.append(core)
    for core in sorted(same_call_cores, key=len, reverse=True):
        for m in re.finditer(rf"\b{re.escape(core)}\b", t, flags=re.IGNORECASE):
            if _overlaps_any(m.start(), m.end(), preserved_ranges):
                continue
            _add(m.start(), m.end(), "PERSON", "PERSON", None, priority=78)

    return candidates, meta


def _select_non_overlapping(candidates: List[_SpanCandidate]) -> List[_SpanCandidate]:
    """Longest-match-first, priority-aware, non-overlapping span selection."""
    ordered = sorted(
        candidates,
        key=lambda c: (-(c.end - c.start), -c.priority, c.start),
    )
    accepted: List[_SpanCandidate] = []
    for c in ordered:
        if any(not (c.end <= a.start or c.start >= a.end) for a in accepted):
            continue
        accepted.append(c)
    accepted.sort(key=lambda c: c.start)
    return accepted


def _scrub_stateless_str(text: str) -> str:
    """Stateless Safe Harbor scrub used for error sanitization when no session is active."""
    if not text:
        return ""
    cands, _ = _collect_safe_harbor_spans(text)
    chosen = _select_non_overlapping(cands)
    if not chosen:
        return text
    out: List[str] = []
    cursor = 0
    for c in chosen:
        out.append(text[cursor : c.start])
        out.append(c.fixed_token if c.fixed_token else f"[{c.token_prefix}_REDACTED]")
        cursor = c.end
    out.append(text[cursor:])
    return "".join(out)


@dataclass
class _PhiSession:
    session_id: str
    created_at: float
    expires_at: float
    ttl_sec: float
    token_to_value: Dict[str, str] = field(default_factory=dict)
    value_to_token: Dict[str, str] = field(default_factory=dict)
    counters: Dict[str, int] = field(default_factory=dict)
    preserve_names: Set[str] = field(default_factory=set)
    deferred_person_names: Set[str] = field(default_factory=set)

    def clear(self) -> None:
        self.token_to_value.clear()
        self.value_to_token.clear()
        self.counters.clear()
        self.preserve_names.clear()
        self.deferred_person_names.clear()


class PhiVault:
    """Thread-safe local TTL PHI vault supporting all 18 HIPAA Safe Harbor identifiers."""

    def __init__(
        self,
        default_ttl_sec: Optional[float] = None,
        *,
        audit_logger: Optional[PhiAuditLogger] = None,
        log_path: Optional[Path | str] = DEFAULT_AUDIT_LOG_PATH,
    ) -> None:
        self._lock = threading.RLock()
        self.default_ttl_sec: float = _resolve_default_ttl(default_ttl_sec)
        self.audit_logger: PhiAuditLogger = (
            audit_logger if audit_logger is not None else PhiAuditLogger(log_path=log_path)
        )
        self._sessions: Dict[str, _PhiSession] = {}

    def _purge_expired_locked(self, *, focus_session_id: Optional[str] = None) -> int:
        now = time.time()
        expired_ids = [
            sid for sid, sess in self._sessions.items()
            if now >= sess.expires_at
        ]
        if not expired_ids:
            return 0
        for sid in expired_ids:
            sess = self._sessions.pop(sid, None)
            ttl_v = sess.ttl_sec if sess else None
            tok_n = len(sess.token_to_value) if sess else 0
            if sess is not None:
                sess.clear()
            self.audit_logger.log_event(
                "PURGE_EXPIRED",
                sid,
                ttl_sec=ttl_v,
                purged_count=1,
                meta={"token_count": tok_n, "source": "rehydrate" if sid == focus_session_id else "lazy_ttl"},
            )
        return len(expired_ids)

    def _get_active_session_locked(self, session_id: str, *, source: str = "access") -> _PhiSession:
        sess = self._sessions.get(session_id)
        if sess is not None and time.time() >= sess.expires_at:
            self._purge_expired_locked(focus_session_id=session_id)
            raise PhiSessionExpiredError(f"PHI vault session '{session_id}' has expired.")
        self._purge_expired_locked()
        sess = self._sessions.get(session_id)
        if sess is None:
            raise PhiSessionExpiredError(f"PHI vault session '{session_id}' does not exist or was purged.")
        return sess

    def create_session(
        self,
        ttl_sec: Optional[float] = None,
        *,
        preserve_names: Optional[Iterable[str]] = None,
    ) -> str:
        eff_ttl = float(self.default_ttl_sec if ttl_sec is None else ttl_sec)
        now = time.time()
        sid = f"phi_{uuid.uuid4().hex[:16]}"
        with self._lock:
            self._purge_expired_locked()
            sess = _PhiSession(
                session_id=sid,
                created_at=now,
                expires_at=now + eff_ttl,
                ttl_sec=eff_ttl,
                preserve_names={str(n).strip() for n in (preserve_names or ()) if str(n).strip()},
            )
            self._sessions[sid] = sess
            self.audit_logger.log_event(
                "SESSION_CREATE",
                sid,
                ttl_sec=eff_ttl,
                purged_count=0,
            )
        return sid

    def session_exists(self, session_id: str) -> bool:
        with self._lock:
            self._purge_expired_locked()
            return session_id in self._sessions

    def _assign_token(self, sess: _PhiSession, cand: _SpanCandidate) -> str:
        if cand.category == "PERSON":
            for core in _extract_bare_person_cores(cand.raw_value):
                if core.lower() != cand.raw_value.lower():
                    sess.deferred_person_names.add(core)
        if cand.fixed_token:
            tok = cand.fixed_token
            # If the same fixed token already holds an authoritative value, keep it unless unset
            sess.token_to_value.setdefault(tok, cand.raw_value)
            sess.value_to_token.setdefault(cand.raw_value, tok)
            return tok
        existing = sess.value_to_token.get(cand.raw_value)
        if existing:
            return existing
        idx = sess.counters.get(cand.token_prefix, 0) + 1
        sess.counters[cand.token_prefix] = idx
        tok = f"[{cand.token_prefix}_{idx}]"
        sess.token_to_value[tok] = cand.raw_value
        sess.value_to_token[cand.raw_value] = tok
        return tok

    def _redact_string_locked(
        self,
        sess: _PhiSession,
        text: str,
        *,
        patient_meta: Optional[Dict[str, str]] = None,
        preserve_names: Optional[Iterable[str]] = None,
    ) -> Tuple[str, Dict[str, str], Dict[str, int]]:
        if preserve_names:
            for pn in preserve_names:
                s = str(pn or "").strip()
                if s:
                    sess.preserve_names.add(s)

        cands, meta = _collect_safe_harbor_spans(
            text or "",
            patient_meta=patient_meta,
            preserved_forms=sess.preserve_names,
            known_value_to_token=sess.value_to_token,
            deferred_person_names=sess.deferred_person_names,
        )
        # Ensure authoritative patient_meta fields are recorded in token_to_value even if absent from this string
        auth_token_keys = (
            ("patient_name", "[PATIENT_NAME]"),
            ("record_number", "[RECORD_ID]"),
            ("dob", "[DOB]"),
            ("doi", "[DOI]"),
            ("visit_date", "[VISIT_DATE]"),
        )
        for mk, mtok in auth_token_keys:
            mv = meta.get(mk, "")
            if mv:
                sess.token_to_value.setdefault(mtok, mv)
                sess.value_to_token.setdefault(mv, mtok)
        pat_sur = _extract_surname(meta.get("patient_name", ""))
        if pat_sur:
            sess.token_to_value.setdefault("[PATIENT_SURNAME]", pat_sur)
            if len(pat_sur) >= 3 and not _is_clinical_allowlisted(pat_sur):
                sess.value_to_token.setdefault(pat_sur, "[PATIENT_SURNAME]")

        chosen = _select_non_overlapping(cands)
        if not chosen:
            return text or "", meta, {}

        t = text or ""
        parts: List[str] = []
        cursor = 0
        cat_counts: Dict[str, int] = {}
        for c in chosen:
            parts.append(t[cursor : c.start])
            tok = self._assign_token(sess, c)
            parts.append(tok)
            cursor = c.end
            cat_counts[c.category] = cat_counts.get(c.category, 0) + 1
        parts.append(t[cursor:])
        return "".join(parts), meta, cat_counts

    def redact_text(
        self,
        session_id: str,
        text: str,
        patient_meta: Optional[Dict[str, str]] = None,
        *,
        preserve_names: Optional[Iterable[str]] = None,
    ) -> Tuple[str, Dict[str, str], Dict[str, str]]:
        """Redact all 18 Safe Harbor identifiers in text; return (redacted_text, extracted_meta, repl_map)."""
        with self._lock:
            sess = self._get_active_session_locked(session_id, source="redact_text")
            redacted_text, meta, cat_counts = self._redact_string_locked(
                sess,
                text,
                patient_meta=patient_meta,
                preserve_names=preserve_names,
            )
            repl_map = dict(sess.token_to_value)
            ttl_v = sess.ttl_sec
            self.audit_logger.log_event(
                "REDACT",
                session_id,
                category_counts=cat_counts,
                ttl_sec=ttl_v,
                meta={"token_count": len(repl_map), "source": "redact_text"},
            )
        return redacted_text, meta, repl_map

    def redact_value(
        self,
        session_id: str,
        value: Any,
        *,
        preserve_names: Optional[Iterable[str]] = None,
    ) -> Any:
        """Recursively redact strings, lists, tuples, and dicts using session state + Safe Harbor patterns."""
        with self._lock:
            sess = self._get_active_session_locked(session_id, source="redact_value")
            agg_counts: Dict[str, int] = {}

            def _walk(v: Any) -> Any:
                if isinstance(v, str):
                    red_s, _, cc = self._redact_string_locked(sess, v, preserve_names=preserve_names)
                    for ck, cv in cc.items():
                        agg_counts[ck] = agg_counts.get(ck, 0) + cv
                    return red_s
                if isinstance(v, list):
                    return [_walk(item) for item in v]
                if isinstance(v, tuple):
                    return tuple(_walk(item) for item in v)
                if isinstance(v, dict):
                    return {k: _walk(dv) for k, dv in v.items()}
                return v

            out = _walk(value)
            if agg_counts:
                self.audit_logger.log_event(
                    "REDACT",
                    session_id,
                    category_counts=agg_counts,
                    ttl_sec=sess.ttl_sec,
                    meta={"token_count": len(sess.token_to_value), "source": "redact_value"},
                )
            return out

    def rehydrate(self, session_id: str, value: Any) -> Any:
        """Restore PHI placeholders locally; fails closed with PhiSessionExpiredError if missing/expired."""
        with self._lock:
            sess = self._get_active_session_locked(session_id, source="rehydrate")
            ordered_items = sorted(
                sess.token_to_value.items(),
                key=lambda kv: len(kv[0]),
                reverse=True,
            )
            ttl_v = sess.ttl_sec

            rehydrated_hits = 0

            def _restore(v: Any) -> Any:
                nonlocal rehydrated_hits
                if isinstance(v, str):
                    out = v
                    for tok, orig in ordered_items:
                        if tok in out:
                            rehydrated_hits += out.count(tok)
                            out = out.replace(tok, orig)
                    return out
                if isinstance(v, list):
                    return [_restore(item) for item in v]
                if isinstance(v, tuple):
                    return tuple(_restore(item) for item in v)
                if isinstance(v, dict):
                    return {k: _restore(dv) for k, dv in v.items()}
                return v

            result = _restore(value)
            self.audit_logger.log_event(
                "REHYDRATE",
                session_id,
                category_counts={"TOKENS_RESTORED": rehydrated_hits},
                ttl_sec=ttl_v,
                meta={"token_count": len(ordered_items)},
            )
            return result

    def log_bedrock_request(
        self,
        session_id: str,
        *,
        model_id: str = "",
        region: str = "",
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._lock:
            sess = self._get_active_session_locked(session_id, source="bedrock_request")
            merged_meta = dict(meta or {})
            if model_id:
                merged_meta["model_id"] = model_id
            if region:
                merged_meta["region"] = region
            self.audit_logger.log_event(
                "BEDROCK_REQUEST",
                session_id,
                ttl_sec=sess.ttl_sec,
                meta=merged_meta,
            )

    def find_unrehydrated_tokens(self, value: Any) -> List[str]:
        """Return deduplicated vault placeholder tokens still present in a nested structure."""
        found: List[str] = []
        seen: Set[str] = set()

        def _scan(v: Any) -> None:
            if isinstance(v, str):
                for m in VAULT_TOKEN_RE.finditer(v):
                    tok = m.group(0)
                    if tok not in seen:
                        seen.add(tok)
                        found.append(tok)
            elif isinstance(v, (list, tuple)):
                for item in v:
                    _scan(item)
            elif isinstance(v, dict):
                for dv in v.values():
                    _scan(dv)

        _scan(value)
        return found

    def sanitize_error(self, exc_or_msg: Any, session_id: Optional[str] = None) -> str:
        """Remove any raw PHI values from an exception or log message before logging/HTTP response."""
        raw = str(exc_or_msg or "")
        if not raw:
            return ""
        out = raw
        with self._lock:
            if session_id and session_id in self._sessions:
                sess = self._sessions[session_id]
                for orig, tok in sorted(sess.value_to_token.items(), key=lambda kv: len(kv[0]), reverse=True):
                    if orig:
                        out = re.sub(re.escape(orig), tok, out, flags=re.IGNORECASE)
        out = _scrub_stateless_str(out)
        return out[:500]

    def purge_expired(self) -> int:
        with self._lock:
            return self._purge_expired_locked()

    def purge_session(self, session_id: str) -> bool:
        with self._lock:
            self._purge_expired_locked()
            sess = self._sessions.pop(session_id, None)
            if sess is None:
                return False
            ttl_v = sess.ttl_sec
            tok_n = len(sess.token_to_value)
            sess.clear()
            self.audit_logger.log_event(
                "PURGE_EXPLICIT",
                session_id,
                ttl_sec=ttl_v,
                purged_count=1,
                meta={"token_count": tok_n},
            )
            return True

    def clear_all(self) -> int:
        with self._lock:
            count = len(self._sessions)
            for sess in self._sessions.values():
                sess.clear()
            self._sessions.clear()
            self.audit_logger.log_event(
                "CLEAR_ALL",
                "ALL",
                purged_count=count,
            )
            return count
