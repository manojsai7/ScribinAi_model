"""
eval_metrics.py: Clinical ASR evaluation metrics (without Whisper EnglishTextNormalizer).

Computes all benchmark criteria:
  - Acoustic Word Error Rate (norm_wer_pct) & Character Error Rate (norm_cer_pct)
  - Formatting-preserving Raw WER & Raw CER (raw_wer_pct, raw_cer_pct)
  - Patient Header/Name Exact Match %, Name CER %, and Name Char Similarity
  - Date Semantic Accuracy %, Exact Clinic Format (M/D/YY) Accuracy %, and Date CER %
  - Numbers & Measurements Accuracy %
  - Medical/Clinical Terminology & Abbreviation Accuracy %
  - Formatting Compliance (punctuation F1 %, period/comma/colon match %)
  - Processing Speed (total_audio_min, sec_per_audio_min, realtime_factor)
"""
from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any

from jiwer import cer as jiwer_cer
from jiwer import wer as jiwer_wer

from postprocess import postprocess_transcript

DATE_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b")
NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
ACRONYM_RE = re.compile(r"\b(?:[A-Z]{2,8}|[A-Z]/[A-Z])\b")
PUNCT_CHARS = (".", ",", ":", "?")

_COMMON_UPPER_WORDS = {
    "THE", "AND", "FOR", "WITH", "SHE", "HER", "HIS", "HAS", "HAD", "WAS", "ARE",
    "NOT", "NEW", "OLD", "YES", "ALL", "ANY", "BUT", "CAN", "DID", "OUT", "OFF",
    "ONE", "TWO", "SIX", "TEN", "DAY", "WEEK", "LEFT", "RIGHT", "SIDE", "PLAN",
}
_MEDICAL_SUFFIX_RE = re.compile(
    r"\b[a-z]{4,}(?:itis|osis|ectomy|otomy|scopy|oma|pathy|algia|emia|uria|plasia|"
    r"mycin|cillin|cycline|statin|prazole|sartan|olol|mab|nib|vir|azole|cort|caine)\b",
    re.IGNORECASE,
)
_DEFAULT_CLINICAL_TERMS = {
    "biopsy", "lesion", "erythema", "pruritus", "alopecia", "melanoma", "carcinoma",
    "eczema", "psoriasis", "acne", "rosacea", "keratosis", "nevus", "nevi",
    "folliculitis", "tinea", "cellulitis", "abscess", "cyst", "nodule", "papule",
    "plaque", "macule", "urticaria", "verruca", "herpes", "impetigo", "vitiligo",
    "botox", "filler", "microneedling", "retinoid", "tretinoin", "hydrocortisone",
    "clobetasol", "ketoconazole", "mupirocin", "doxycycline", "cephalexin",
    "prednisone", "triamcinolone", "lidocaine", "epinephrine", "azithromycin",
    "hypertrophic", "seborrheic", "actinic", "basal", "squamous", "benign",
    "malignant", "subcutaneous", "intralesional", "topical", "erythematous",
    "hyperpigmentation", "keloid", "comedones", "telangiectasia", "cryotherapy",
    "excision", "curettage", "suture", "sutures", "ulcer", "scaling", "crusting",
    "cheek", "forehead", "temple", "nasolabial", "scalp", "eyelid", "mandible",
    "perioral", "glabella", "bilateral", "unilateral", "follow-up", "repeat",
}


def load_custom_medical_terms(path: str | Path | None = None) -> set[str]:
    terms = set(_DEFAULT_CLINICAL_TERMS)
    if path:
        p = Path(path)
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                w = line.strip().lower()
                if w and not w.startswith("#"):
                    terms.add(w)
    return terms


def normalize_for_wer(text: str) -> str:
    """Lowercase and strip punctuation for acoustic-only WER/CER (never alters stored labels)."""
    s = text.lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def extract_first_date_raw(text: str) -> str | None:
    m = DATE_RE.search(text)
    return m.group(0) if m else None


def canonicalize_date(date_str: str | None) -> str | None:
    if not date_str:
        return None
    m = DATE_RE.search(date_str)
    if not m:
        return None
    mo, da, yr = int(m.group(1)), int(m.group(2)), m.group(3)
    return f"{mo}/{da}/{yr[-2:]}"


def extract_header_name(text: str) -> str:
    m = DATE_RE.search(text)
    if not m:
        return ""
    return normalize_for_wer(text[: m.start()])


def extract_clinical_tokens(text: str, clinical_terms: set[str]) -> list[str]:
    """Extract clinical acronyms/abbreviations and domain medical terms present in text."""
    found: list[str] = []
    for ac in ACRONYM_RE.findall(text):
        if ac not in _COMMON_UPPER_WORDS:
            found.append(ac.lower())
    for m in _MEDICAL_SUFFIX_RE.findall(text):
        found.append(m.lower())
    for tok in re.findall(r"\b[a-zA-Z][a-zA-Z\-]{2,}\b", text):
        tl = tok.lower()
        if tl in clinical_terms:
            found.append(tl)
    return found


def _extract_non_date_numbers(text: str) -> list[str]:
    """Extract numeric tokens outside header date expressions (dosages, ages, counts)."""
    no_dates = DATE_RE.sub(" ", text)
    return NUMBER_RE.findall(no_dates)


def _multiset_recall(ref_items: list[str], hyp_items: list[str]) -> tuple[int, int]:
    """Return (matched_count, total_ref_count) preserving multiplicities."""
    if not ref_items:
        return 0, 0
    pool = list(hyp_items)
    matched = 0
    for item in ref_items:
        if item in pool:
            matched += 1
            pool.remove(item)
    return matched, len(ref_items)


def _punct_counts(text: str) -> dict[str, int]:
    return {ch: text.count(ch) for ch in PUNCT_CHARS}


def compute_dataset_metrics(
    references: list[str],
    hypotheses: list[str],
    apply_postprocess: bool = True,
    normalize_dates: bool = True,
    medical_terms_path: str | Path | None = None,
    durations_sec: list[float] | None = None,
    elapsed_sec: float | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute all clinical ASR comparison metrics across a dataset split."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have identical length.")

    clinical_terms = load_custom_medical_terms(medical_terms_path)
    proc_hyps = [
        postprocess_transcript(h, normalize_dates=normalize_dates) if apply_postprocess else h
        for h in hypotheses
    ]

    norm_refs = [normalize_for_wer(r) for r in references]
    norm_hyps = [normalize_for_wer(h) for h in proc_hyps]

    valid_norm = [(r, h) for r, h in zip(norm_refs, norm_hyps) if r]
    norm_wer = float(jiwer_wer([r for r, _ in valid_norm], [h for _, h in valid_norm])) if valid_norm else 0.0
    norm_cer = float(jiwer_cer([r for r, _ in valid_norm], [h for _, h in valid_norm])) if valid_norm else 0.0

    # Raw (punctuation + casing preserved) WER/CER without EnglishTextNormalizer
    valid_raw = [(r.strip(), h.strip()) for r, h in zip(references, proc_hyps) if r.strip()]
    raw_wer = float(jiwer_wer([r for r, _ in valid_raw], [h for _, h in valid_raw])) if valid_raw else 0.0
    raw_cer = float(jiwer_cer([r for r, _ in valid_raw], [h for _, h in valid_raw])) if valid_raw else 0.0

    date_total, date_sem_hits, date_fmt_hits = 0, 0, 0
    date_ref_strs: list[str] = []
    date_hyp_strs: list[str] = []

    header_total, header_exact = 0, 0
    header_sims: list[float] = []
    header_ref_strs: list[str] = []
    header_hyp_strs: list[str] = []

    num_hits, num_total = 0, 0
    med_hits, med_total = 0, 0

    punct_tp, punct_ref_sum, punct_hyp_sum = 0, 0, 0
    period_exact, period_total = 0, 0
    comma_exact, comma_total = 0, 0
    colon_exact, colon_total = 0, 0

    per_row: list[dict[str, Any]] = []

    for ref, hyp, nr, nh in zip(references, proc_hyps, norm_refs, norm_hyps):
        clip_wer = float(jiwer_wer(nr, nh)) if nr else 0.0
        clip_cer = float(jiwer_cer(nr, nh)) if nr else 0.0

        # Dates (semantic M/D/YY + exact string format + Date CER)
        ref_d_raw = extract_first_date_raw(ref)
        hyp_d_raw = extract_first_date_raw(hyp)
        ref_d_can = canonicalize_date(ref_d_raw)
        hyp_d_can = canonicalize_date(hyp_d_raw)
        date_ok: bool | None = None
        if ref_d_can is not None:
            date_total += 1
            date_ok = ref_d_can == hyp_d_can
            if date_ok:
                date_sem_hits += 1
            if ref_d_raw == hyp_d_raw:
                date_fmt_hits += 1
            date_ref_strs.append(ref_d_raw or "")
            date_hyp_strs.append(hyp_d_raw or "")

        # Patient Names / Headers (Exact Match + Char Similarity + Header CER)
        ref_h = extract_header_name(ref)
        hyp_h = extract_header_name(hyp)
        h_sim: float | None = None
        h_cer: float | None = None
        if ref_h:
            header_total += 1
            cmp_hyp_h = hyp_h or " ".join(nh.split()[: max(len(ref_h.split()), 2)])
            h_sim = float(difflib.SequenceMatcher(None, ref_h.replace(" ", ""), cmp_hyp_h.replace(" ", "")).ratio())
            header_sims.append(h_sim)
            if ref_h == hyp_h:
                header_exact += 1
            h_cer = float(jiwer_cer(ref_h, cmp_hyp_h))
            header_ref_strs.append(ref_h)
            header_hyp_strs.append(cmp_hyp_h)

        # Numbers & Medical terminology
        nh_hit, nh_tot = _multiset_recall(_extract_non_date_numbers(ref), _extract_non_date_numbers(hyp))
        num_hits += nh_hit
        num_total += nh_tot

        mh_hit, mh_tot = _multiset_recall(
            extract_clinical_tokens(ref, clinical_terms),
            extract_clinical_tokens(hyp, clinical_terms),
        )
        med_hits += mh_hit
        med_total += mh_tot

        # Punctuation / Formatting compliance
        rp = _punct_counts(ref)
        hp = _punct_counts(hyp)
        for ch in PUNCT_CHARS:
            punct_tp += min(rp[ch], hp[ch])
            punct_ref_sum += rp[ch]
            punct_hyp_sum += hp[ch]
        if rp["."] > 0:
            period_total += 1
            if rp["."] == hp["."]:
                period_exact += 1
        if rp[","] > 0:
            comma_total += 1
            if rp[","] == hp[","]:
                comma_exact += 1
        if rp[":"] > 0:
            colon_total += 1
            if rp[":"] == hp[":"]:
                colon_exact += 1

        per_row.append({
            "norm_wer": round(clip_wer, 4),
            "norm_cer": round(clip_cer, 4),
            "date_match": date_ok,
            "header_char_sim": round(h_sim, 4) if h_sim is not None else None,
            "header_cer": round(h_cer, 4) if h_cer is not None else None,
            "ref_periods": rp["."],
            "hyp_periods": hp["."],
            "processed_hyp": hyp,
        })

    punct_prec = (punct_tp / punct_hyp_sum) if punct_hyp_sum else 1.0
    punct_rec = (punct_tp / punct_ref_sum) if punct_ref_sum else 1.0
    punct_f1 = (2 * punct_prec * punct_rec / (punct_prec + punct_rec)) if (punct_prec + punct_rec) else 0.0

    header_cer_pct = round(float(jiwer_cer(header_ref_strs, header_hyp_strs)) * 100.0, 2) if header_ref_strs else None
    date_cer_pct = round(float(jiwer_cer(date_ref_strs, date_hyp_strs)) * 100.0, 2) if date_ref_strs else None

    total_audio_min = round(sum(durations_sec) / 60.0, 2) if durations_sec else None
    sec_per_audio_min = (
        round(elapsed_sec / total_audio_min, 2) if (elapsed_sec is not None and total_audio_min) else None
    )
    rtf = (
        round(elapsed_sec / sum(durations_sec), 4)
        if (elapsed_sec is not None and durations_sec and sum(durations_sec) > 0)
        else None
    )

    summary = {
        "num_clips": len(references),
        "norm_wer_pct": round(norm_wer * 100.0, 2),
        "norm_cer_pct": round(norm_cer * 100.0, 2),
        "raw_wer_pct": round(raw_wer * 100.0, 2),
        "raw_cer_pct": round(raw_cer * 100.0, 2),
        "medical_term_acc_pct": round(100.0 * med_hits / med_total, 2) if med_total else None,
        "medical_term_samples": med_total,
        "numbers_acc_pct": round(100.0 * num_hits / num_total, 2) if num_total else None,
        "numbers_samples": num_total,
        "date_semantic_acc_pct": round(100.0 * date_sem_hits / date_total, 2) if date_total else None,
        "date_exact_format_acc_pct": round(100.0 * date_fmt_hits / date_total, 2) if date_total else None,
        "date_cer_pct": date_cer_pct,
        "date_samples": date_total,
        "header_exact_match_pct": round(100.0 * header_exact / header_total, 2) if header_total else None,
        "header_cer_pct": header_cer_pct,
        "header_mean_char_sim": round(sum(header_sims) / len(header_sims), 4) if header_sims else None,
        "header_samples": header_total,
        "punct_f1_pct": round(punct_f1 * 100.0, 2),
        "period_count_match_pct": round(100.0 * period_exact / period_total, 2) if period_total else None,
        "comma_count_match_pct": round(100.0 * comma_exact / comma_total, 2) if comma_total else None,
        "colon_count_match_pct": round(100.0 * colon_exact / colon_total, 2) if colon_total else None,
        "total_audio_min": total_audio_min,
        "elapsed_sec": round(elapsed_sec, 2) if elapsed_sec is not None else None,
        "sec_per_audio_min": sec_per_audio_min,
        "realtime_factor": rtf,
    }
    return summary, per_row
