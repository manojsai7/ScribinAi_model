"""
pipeline/prior_docs.py: Stage 6A Prior-Document Store & Spoken Carry-Forward Resolver.

Indexes prior patient clinical notes (.docx or .txt / JSON) by:
  - doc_id (filename stem or explicit ID)
  - record_number (Record #)
  - patient_name
  - visit_date (normalized M/D/YYYY and M/D/YY)
  - note_type (FOLLOWUP NOTE, NEW PATIENT EVALUATION, SURGICAL COST LETTER, etc.)

Parses spoken dictation directives such as:
  - "copy and paste diagnostic impression from the follow-up note of 11-19-26"
  - "copy previous note from 10-13-26, change title to follow up note"
  - "copy and paste initial note 9-19-26, change weight to 264"
  - "from previous document id 123456, fetch diagnostic impression"
  - "this should be a systems macro"

Never fabricates missing prior text; missing references return explicit review flags.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date as _dt_date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import docx

DEFAULT_PRIOR_DIR = Path("prior_docs")

_SECTION_KEYS: List[Tuple[str, re.Pattern[str]]] = [
    ("chief_complaint", re.compile(r"^Chief\s+Complaint\s*:\s*(.*)$", re.I)),
    ("hpi", re.compile(r"^History\s+of\s+Present\s+Illness\s*:\s*(.*)$", re.I)),
    ("subjective", re.compile(r"^Subjective\s*:\s*(.*)$", re.I)),
    ("family_history", re.compile(r"^Family\s+History\s*:\s*(.*)$", re.I)),
    ("social_history", re.compile(r"^Social\s+History\s*:\s*(.*)$", re.I)),
    ("ros", re.compile(r"^Review\s+of\s+Systems\s*:\s*(.*)$", re.I)),
    ("pmh", re.compile(r"^Past\s+Medical\s+History\s*:\s*(.*)$", re.I)),
    ("psh", re.compile(r"^Past\s+Surgical\s+History\s*:\s*(.*)$", re.I)),
    ("medications", re.compile(r"^Medications?\s*:\s*(.*)$", re.I)),
    ("allergies", re.compile(r"^Allergies\s*:\s*(.*)$", re.I)),
    ("physical_exam", re.compile(r"^Physical\s+Examinations?\s*:\s*(.*)$", re.I)),
    ("imaging", re.compile(r"^(?:Imaging|Radiology(?:\s+Data|\s+Review)?)\s*:\s*(.*)$", re.I)),
    ("diagnostic_assessment", re.compile(r"^Diagnostic\s+(?:Assessment|Impression)\s*:\s*(.*)$", re.I)),
    ("treatment_plan", re.compile(r"^Treatment\s*/?\s*Plan\s*:\s*(.*)$", re.I)),
]

_HEADER_META_PATTERNS = {
    "patient_name": re.compile(r"^Patient\s+Name\s*:\s*(.+)$", re.I),
    "record_number": re.compile(r"^Record\s*#?\s*:\s*(.+)$", re.I),
    "visit_date": re.compile(r"^Date\s*:\s*(.+)$", re.I),
    "dob": re.compile(r"^Date\s+of\s+Birth\s*:\s*(.+)$", re.I),
    "doi": re.compile(r"^Date\s+of\s+Injury\s*:\s*(.+)$", re.I),
}

_DATE_TOKEN_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b")

# Spoken fetch / copy-paste directives observed in real Alex & Jessica dictations
_FETCH_PATTERNS = [
    re.compile(
        r"(?:copy\s+(?:and\s+paste\s+)?|fetch\s+(?:from\s+)?|pull\s+(?:from\s+)?)"
        r"(?:the\s+)?(?P<section>diagnostic\s+(?:impression|assessment)|physical\s+exam(?:ination)?|"
        r"review\s+of\s+systems|medications|allergies|past\s+(?:medical|surgical)\s+history|"
        r"previous\s+(?:new\s+patient\s+evaluation|follow[\-\s]?up\s+note|note)|"
        r"initial\s+(?:note|evaluation)|follow[\-\s]?up\s+note)?"
        r"(?:\s*(?:from|of|on|dated))?\s*"
        r"(?:(?:the\s+)?(?P<note_hint>follow[\-\s]?up\s+note|new\s+patient\s+evaluation|initial\s+note|previous\s+(?:document|doc|note)|earlier\s+(?:document|doc|note)))?"
        r"(?:\s*(?:id|#|number)\s*(?P<doc_id>[A-Za-z0-9\-_]{3,}))?"
        r"(?:\s*(?:of|from|on|dated)?\s*(?P<date>\d{1,2}[/-]\d{1,2}[/-]\d{2,4}))?"
        r"(?:\s*,?\s*change\s+(?P<override_field>[a-z\s]{2,25}?)\s+to\s+(?P<override_val>[A-Za-z0-9./\- ]{1,30}?)(?=[.,;\n]|$))?",
        re.IGNORECASE,
    ),
    re.compile(
        r"from\s+(?:the\s+)?(?:previous|earlier)\s+(?:document|doc|note)"
        r"(?:\s*(?:id|#)?\s*(?P<doc_id>[A-Za-z0-9\-_]{3,}))?"
        r"(?:\s*,?\s*(?:fetch|pull|copy)\s+(?P<section>[a-z\s]{3,40}?))?"
        r"(?:\s*(?:of|from|on|dated)\s+(?P<date>\d{1,2}[/-]\d{1,2}[/-]\d{2,4}))?(?=[.,;\n]|$)",
        re.IGNORECASE,
    ),
]

_MACRO_RE = re.compile(
    r"\b(?:this\s+should\s+be\s+a\s+)?(?:systems\s+macro|normal\s+review\s+of\s+systems|"
    r"review\s+of\s+systems\s+macro|normal\s+physical\s+exam(?:ination)?\s+macro)\b",
    re.IGNORECASE,
)


def _canon_date_key(raw: str, *, prefer_past: bool = False) -> str:
    m = _DATE_TOKEN_RE.search(raw or "")
    if not m:
        return (raw or "").strip()
    mo, da, yr = int(m.group(1)), int(m.group(2)), m.group(3)
    if len(yr) == 2:
        y2 = int(yr)
        cur_yy = _dt_date.today().year % 100
        # 2-digit years ahead of current_yy+1 (e.g. 60, 84, 99) map to 19xx; DOB also pivots cleanly
        century = "19" if (y2 > cur_yy + 1 or (prefer_past and y2 >= cur_yy)) else "20"
        yr4 = f"{century}{yr}"
    else:
        yr4 = yr
    return f"{mo:02d}/{da:02d}/{yr4}"


def _date_sort_key(doc: "PriorDocument") -> Tuple[int, float]:
    m = _DATE_TOKEN_RE.search(_canon_date_key(doc.visit_date or ""))
    ymd = (int(m.group(3)) * 10000 + int(m.group(1)) * 100 + int(m.group(2))) if m else 0
    return (ymd, float(doc.created_at or 0.0))


def _section_canonical(raw_sec: str) -> Optional[str]:
    s = (raw_sec or "").strip().lower()
    if not s:
        return None
    if "diagnostic" in s or "impression" in s or "assessment" in s:
        return "diagnostic_assessment"
    if "physical" in s or "exam" in s:
        return "physical_exam"
    if "system" in s or "ros" in s:
        return "ros"
    if "med" in s:
        return "medications"
    if "allerg" in s:
        return "allergies"
    if "surgical" in s:
        return "psh"
    if "medical" in s:
        return "pmh"
    if "previous" in s or "initial" in s or "follow" in s:
        return "full_note"
    return None


@dataclass
class PriorDocument:
    doc_id: str
    note_type: str = ""
    patient_name: str = ""
    record_number: str = ""
    visit_date: str = ""
    dob: str = ""
    doi: str = ""
    sections: Dict[str, str] = field(default_factory=dict)
    full_text: str = ""
    source_name: str = ""
    created_at: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def parse_clinical_text_to_prior_doc(
    text: str,
    *,
    doc_id: Optional[str] = None,
    source_name: str = "",
) -> PriorDocument:
    """Parse raw clinical note lines into a structured PriorDocument."""
    lines = [" ".join(ln.split()).strip() for ln in text.splitlines() if ln.strip()]
    meta: Dict[str, str] = {}
    sections: Dict[str, str] = {}
    note_type = ""

    cur_sec: Optional[str] = None
    cur_buf: List[str] = []

    def flush_sec() -> None:
        nonlocal cur_sec, cur_buf
        if cur_sec and cur_buf:
            sections[cur_sec] = "\n".join(cur_buf).strip()
        cur_sec, cur_buf = None, []

    for idx, ln in enumerate(lines):
        if idx == 0 and ln.isupper() and len(ln.split()) <= 6:
            note_type = ln
            continue
        if re.match(r"^(?:Thomas\s+F\.\s+Roush|Jason\s+M\.\s+Highsmith|Spine\s+Surgeon|Board\s+Certified|Sincerely|[A-Z]{2,5}/pmt|Dictated\s+but)", ln, re.I):
            flush_sec()
            continue

        matched_meta = False
        for mk, mpat in _HEADER_META_PATTERNS.items():
            mm = mpat.match(ln)
            if mm:
                meta[mk] = mm.group(1).strip()
                matched_meta = True
                break
        if matched_meta:
            continue

        matched_sec = False
        for sk, spat in _SECTION_KEYS:
            sm = spat.match(ln)
            if sm:
                flush_sec()
                cur_sec = sk
                val = sm.group(1).strip()
                if val:
                    cur_buf.append(val)
                matched_sec = True
                break
        if matched_sec:
            continue

        if cur_sec:
            cur_buf.append(ln)

    flush_sec()

    # Fallback filename metadata extraction: DC-22089_NAME_RECORD_SEX_AGE_DOB_DOI_VISITDATE_...
    if source_name:
        m = re.match(
            r"^DC-\d+_([A-Za-z0-9\-]+)_(\d+)_[MF]_\d+_(\d{2}-\d{2}-\d{4})_(\d{2}-\d{2}-\d{4})?_(\d{2}-\d{2}-\d{4})?",
            Path(source_name).stem,
        )
        if m:
            meta.setdefault("patient_name", m.group(1).replace("-", " ").title())
            meta.setdefault("record_number", m.group(2))
            meta.setdefault("dob", m.group(3).replace("-", "/"))
            if m.group(4):
                meta.setdefault("doi", m.group(4).replace("-", "/"))
            if m.group(5):
                meta.setdefault("visit_date", m.group(5).replace("-", "/"))

    did = doc_id or meta.get("record_number") or Path(source_name).stem or f"doc_{uuid.uuid4().hex[:8]}"
    return PriorDocument(
        doc_id=str(did),
        note_type=note_type,
        patient_name=meta.get("patient_name", ""),
        record_number=meta.get("record_number", ""),
        visit_date=_canon_date_key(meta.get("visit_date", "")),
        dob=_canon_date_key(meta.get("dob", "")),
        doi=_canon_date_key(meta.get("doi", "")),
        sections=sections,
        full_text="\n".join(lines),
        source_name=source_name,
    )


def parse_docx_to_prior_doc(docx_path: Path | str, doc_id: Optional[str] = None) -> PriorDocument:
    p = Path(docx_path)
    d = docx.Document(str(p))
    txt = "\n".join(par.text for par in d.paragraphs if par.text.strip())
    return parse_clinical_text_to_prior_doc(txt, doc_id=doc_id, source_name=p.name)


class PriorDocStore:
    """Lightweight JSON-backed local repository of prior patient notes."""

    def __init__(self, store_dir: Path | str = DEFAULT_PRIOR_DIR):
        self.store_dir = Path(store_dir)
        self.index_path = self.store_dir / "index.json"
        self.docs: Dict[str, PriorDocument] = {}
        self._load()

    def _load(self) -> None:
        if not self.index_path.is_file():
            return
        valid_fields = set(PriorDocument.__dataclass_fields__.keys())
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            for k, v in raw.items():
                if not isinstance(v, dict):
                    continue
                filtered = {fk: fv for fk, fv in v.items() if fk in valid_fields}
                if "doc_id" not in filtered:
                    filtered["doc_id"] = str(k)
                try:
                    self.docs[str(k)] = PriorDocument(**filtered)
                except Exception:
                    continue
        except Exception:
            self.docs = {}

    def _save(self) -> None:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        payload = {k: v.to_dict() for k, v in self.docs.items()}
        self.index_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def add_document(self, doc: PriorDocument) -> PriorDocument:
        if not doc.created_at:
            doc.created_at = time.time()
        key = f"{doc.doc_id}__{doc.visit_date.replace('/', '-')}" if doc.visit_date else doc.doc_id
        # Also allow direct lookup by doc.doc_id
        self.docs[key] = doc
        self._save()
        return doc

    def purge_expired(self, max_age_minutes: float) -> int:
        """Delete indexed prior notes older than max_age_minutes (HIPAA session TTL)."""
        if max_age_minutes <= 0 or not self.docs:
            return 0
        cutoff = time.time() - (max_age_minutes * 60.0)
        index_mtime = self.index_path.stat().st_mtime if self.index_path.is_file() else time.time()
        expired_keys: List[str] = []
        for k, doc in list(self.docs.items()):
            ts = float(doc.created_at or 0.0)
            if ts <= 0.0 and doc.source_name:
                src = self.store_dir / Path(doc.source_name).name
                if src.is_file():
                    ts = src.stat().st_mtime
            if ts <= 0.0:
                ts = index_mtime
            if ts < cutoff:
                expired_keys.append(k)

        for k in expired_keys:
            doc = self.docs.pop(k, None)
            if doc and doc.source_name:
                src = self.store_dir / Path(doc.source_name).name
                if src.is_file():
                    try:
                        src.unlink()
                    except OSError:
                        pass
        if expired_keys:
            self._save()
        return len(expired_keys)

    def clear_all(self) -> int:
        """Immediately remove all indexed prior notes and uploaded source files."""
        removed = len(self.docs)
        self.docs.clear()
        if self.store_dir.is_dir():
            for p in list(self.store_dir.iterdir()):
                if p.is_file():
                    try:
                        p.unlink()
                    except OSError:
                        pass
        if self.index_path.is_file():
            try:
                self.index_path.write_text("{}", encoding="utf-8")
            except OSError:
                pass
        return removed

    def add_file(self, path: Path | str, doc_id: Optional[str] = None) -> PriorDocument:
        p = Path(path)
        if p.suffix.lower() == ".docx":
            doc = parse_docx_to_prior_doc(p, doc_id=doc_id)
        else:
            doc = parse_clinical_text_to_prior_doc(
                p.read_text(encoding="utf-8", errors="ignore"),
                doc_id=doc_id,
                source_name=p.name,
            )
        return self.add_document(doc)

    def search(
        self,
        *,
        doc_id: Optional[str] = None,
        record_number: Optional[str] = None,
        patient_name: Optional[str] = None,
        visit_date: Optional[str] = None,
        note_hint: Optional[str] = None,
    ) -> List[PriorDocument]:
        target_date = _canon_date_key(visit_date) if visit_date else ""
        cands = list(self.docs.values())

        if doc_id:
            did_l = doc_id.strip().lower()
            exact = [d for d in cands if d.doc_id.lower() == did_l or did_l in d.source_name.lower()]
            if exact:
                cands = exact
        if record_number:
            rn = record_number.strip()
            rn_hits = [d for d in cands if d.record_number == rn]
            if rn_hits:
                cands = rn_hits
            elif not doc_id:
                return []
        if patient_name and not record_number and not doc_id:
            pn = patient_name.strip().lower()
            cands = [d for d in cands if pn in d.patient_name.lower()]
        if target_date:
            date_hits = [d for d in cands if d.visit_date == target_date]
            if date_hits:
                cands = date_hits
            elif doc_id or record_number:
                # If caller requested a specific date that is missing, do not silently return a wrong date
                return []
        if note_hint:
            nh = note_hint.strip().lower()
            hint_hits = [d for d in cands if nh in d.note_type.lower() or ("initial" in nh and "evaluation" in d.note_type.lower())]
            if hint_hits:
                cands = hint_hits

        return sorted(cands, key=_date_sort_key, reverse=True)


def detect_macros_and_references(text: str) -> Dict[str, object]:
    """Scan cleaned transcript for macro triggers and carry-forward prior-document commands."""
    macros = [m.group(0) for m in _MACRO_RE.finditer(text or "")]
    refs: List[dict] = []
    seen_spans: set[Tuple[int, int]] = set()

    for pat in _FETCH_PATTERNS:
        for m in pat.finditer(text or ""):
            span = m.span()
            if any(not (span[1] <= s or span[0] >= e) for s, e in seen_spans):
                continue
            gd = m.groupdict()
            sec_raw = (gd.get("section") or "").strip()
            note_hint = (gd.get("note_hint") or "").strip()
            doc_id = (gd.get("doc_id") or "").strip()
            date_str = (gd.get("date") or "").strip()
            ov_field = (gd.get("override_field") or "").strip()
            ov_val = (gd.get("override_val") or "").strip()
            if not any((sec_raw, note_hint, doc_id, date_str)):
                continue
            seen_spans.add(span)
            refs.append({
                "raw_phrase": m.group(0).strip(),
                "section_key": _section_canonical(sec_raw or note_hint) or "full_note",
                "section_raw": sec_raw,
                "note_hint": note_hint,
                "doc_id": doc_id,
                "visit_date": _canon_date_key(date_str) if date_str else "",
                "override": {ov_field.lower(): ov_val} if ov_field and ov_val else {},
            })

    return {"macros": macros, "references": refs}


def resolve_prior_references(
    text: str,
    store: PriorDocStore,
    *,
    record_number: Optional[str] = None,
    patient_name: Optional[str] = None,
    explicit_doc_id: Optional[str] = None,
) -> Dict[str, object]:
    """Resolve spoken prior-doc references against PriorDocStore; flag missing documents explicitly."""
    detected = detect_macros_and_references(text)
    resolved_snippets: List[dict] = []
    flags: List[dict] = []

    for ref in detected["references"]:
        matches = store.search(
            doc_id=ref["doc_id"] or explicit_doc_id,
            record_number=record_number,
            patient_name=patient_name,
            visit_date=ref["visit_date"] or None,
            note_hint=ref["note_hint"] or None,
        )
        if not matches:
            flags.append({
                "stage": "prior_docs",
                "action": "flagged",
                "reason": "missing_referenced_prior_document",
                "original": ref["raw_phrase"],
                "details": ref,
            })
            continue

        doc = matches[0]
        sec_key = ref["section_key"]
        if sec_key == "full_note":
            content = doc.full_text
            sec_map = dict(doc.sections)
        else:
            content = doc.sections.get(sec_key, "")
            sec_map = {sec_key: content} if content else {}

        if not content:
            flags.append({
                "stage": "prior_docs",
                "action": "flagged",
                "reason": "missing_section_in_prior_document",
                "original": ref["raw_phrase"],
                "details": {"doc_id": doc.doc_id, "section_key": sec_key},
            })
            continue

        # Apply explicit spoken overrides (e.g. "change weight to 264"); flag unhandled directives
        if ref["override"]:
            for ov_k, ov_v in ref["override"].items():
                if "weight" in ov_k:
                    content = re.sub(
                        r"\bweight\s+is\s+\d+\s*(?:pounds|lbs)?",
                        f"weight is {ov_v} pounds",
                        content,
                        flags=re.IGNORECASE,
                    )
                    for k, v in list(sec_map.items()):
                        sec_map[k] = re.sub(
                            r"\bweight\s+is\s+\d+\s*(?:pounds|lbs)?",
                            f"weight is {ov_v} pounds",
                            v,
                            flags=re.IGNORECASE,
                        )
                else:
                    flags.append({
                        "stage": "prior_docs",
                        "action": "flagged",
                        "reason": "unhandled_prior_override",
                        "original": ref["raw_phrase"],
                        "details": {"doc_id": doc.doc_id, "override_key": ov_k, "override_val": ov_v},
                    })

        resolved_snippets.append({
            "raw_phrase": ref["raw_phrase"],
            "source_doc_id": doc.doc_id,
            "source_visit_date": doc.visit_date,
            "source_note_type": doc.note_type,
            "section_key": sec_key,
            "content": content,
            "sections": sec_map,
            "overrides": ref["override"],
        })

    return {
        "macros": detected["macros"],
        "references": detected["references"],
        "resolved": resolved_snippets,
        "flags": flags,
    }
