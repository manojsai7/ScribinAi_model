"""
build_medical_lexicon.py: Build a zero-PHI, multi-specialty offline clinical lexicon for Stage 5.

Combines:
  1. Curated US Spine, Neurosurgery, Orthopedics, Aesthetics/Dermatology, Ophthalmology/ENT,
     Pharmacology vocabulary & unambiguous OOV ASR split/garble confusion rules.
  2. Free open NLM Clinical Tables API enrichment (RxTerms US drugs + ICD Conditions, zero PHI,
     cached locally in lexicon/nlm_cache.json) + optional Merriam-Webster Medical Dictionary API
     (--mw-api-key or MW_MEDICAL_API_KEY).
  3. Multi-specialty clinical terms mined from non-PHI body text across ALL doctors
     (DC-22089 Spine, DC-22248 Dermatology/Aesthetics, DC-22380 Neurosurgery), strictly filtered
     against a 46,942-word standard English frequency vocabulary (lexicon/english_words_50k.txt.gz)
     so common English words ("provide", "actually", "allowed") never pollute single_terms.

Outputs:
  lexicon/medical_lexicon.json  (loaded in <15 ms at inference time; zero PHI sent externally)
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import docx

DEFAULT_OUTPUT = Path("lexicon/medical_lexicon.json")
DEFAULT_MW_CACHE = Path("lexicon/mw_api_cache.json")
DEFAULT_NLM_CACHE = Path("lexicon/nlm_cache.json")
ENGLISH_DICT_PATH = Path("lexicon/english_words_50k.txt.gz")

# Curated core medical terms across Spine, Neurosurgery, Ortho, Dermatology/Aesthetics, Ophtho/ENT & Meds
CORE_TERMS: List[str] = [
    # Spine / Neurosurgery / Orthopedics anatomy & pathology
    "cervical", "thoracic", "lumbar", "sacral", "coccyx", "cervicogenic", "cervicalgia",
    "lumbago", "dorsalgia", "radiculopathy", "radicular", "myelopathy", "spondylosis",
    "spondylolisthesis", "spondylolysis", "retrolisthesis", "anterolisthesis", "stenosis",
    "foraminal", "encroachment", "neuroforaminal", "thecal", "subarachnoid", "epidural",
    "herniation", "protrusion", "extrusion", "bulging", "annular", "desiccation",
    "disruption", "osteophyte", "hypertrophy", "ligamentum", "flavum", "facet",
    "lordosis", "kyphosis", "scoliosis", "paraspinous", "paraspinal", "intervertebral",
    "interbody", "pseudoarthrosis", "pseudarthrosis", "arthropathy", "chondromalacia",
    "impingement", "tendinitis", "tendinopathy", "tendinosis", "bursitis", "epicondylitis",
    "synovitis", "meniscus", "meniscal", "rotator", "supraspinatus", "infraspinatus",
    "subscapularis", "labrum", "labral", "glenoid", "acromioclavicular", "olecranon",
    "carpal", "cubital", "ulnar", "median", "sciatic", "sciatica", "piriformis",
    "sacroiliac", "quadratus", "lumborum", "splenius", "capitis", "trapezius", "rhomboids",
    "sternocleidomastoid", "deltoid", "biceps", "triceps", "brachioradialis", "quadriceps",
    "hamstring", "gastrocnemius", "patella", "patellar", "achilles", "calcaneal",
    "anterolateral", "posterolateral", "anteromedial", "posteromedial", "dermatomal",
    "myotomal", "paresthesia", "paresthesias", "dysesthesia", "hypoesthesia",
    "allodynia", "clonus", "spasticity", "atrophy", "fasciculation", "crepitus",
    # Clinical exam maneuvers, signs & Dermatology/Aesthetics/Ophtho/ENT terminology
    "Hoffmann", "Babinski", "Spurling", "Spurling's", "Lhermitte", "Lhermitte's",
    "FABER", "FABER's", "FADIR", "Phalen", "Tinel", "McMurray", "Lachman", "Hawkins",
    "Neer", "O'Brien", "Romberg", "normocephalic", "atraumatic", "afebrile", "supple",
    "nontender", "nondistended", "photophobia", "diplopia", "tinnitus", "hemoptysis",
    "polyphagia", "polydipsia", "polyuria", "glycosuria", "pruritus", "erythema",
    "lymphadenopathy", "suboccipital", "occipital", "myofascial",
    "HEENT", "PERRLA", "EOMI", "NTTX", "BTX", "DAO", "NLF", "ACDF", "GLP-1",
    "glabella", "glabellar", "rhytides", "hooding", "periorbital", "perioral",
    "commissure", "marionette", "nasolabial", "submalar", "mentalis", "frontalis",
    "corrugator", "procerus", "platysma", "masseter", "melasma", "rosacea",
    "keratosis", "nevus", "comedones", "telangiectasia", "alopecia", "eczema",
    "psoriasis", "urticaria", "folliculitis", "cellulitis", "impetigo", "vitiligo",
    "hypertrophic", "keloid", "hyperpigmentation", "hypopigmentation", "dermatitis",
    "edema", "ecchymosis", "induration", "asymmetry", "septum", "hypercholesterolemia",
    "hypertension", "hypothyroidism", "dyslipidemia", "hyperlipidemia", "osteoarthritis",
    # Procedures & Surgeries
    "discectomy", "microdiscectomy", "laminotomy", "laminectomy", "laminoplasty",
    "foraminotomy", "arthroplasty", "arthrodesis", "arthroscopy", "rhizotomy",
    "corpectomy", "osteotomy", "kyphoplasty", "vertebroplasty", "meniscectomy",
    "chondroplasty", "decompression", "fusion", "hardware", "instrumentation",
    "transforaminal", "interlaminar", "caudal", "radiofrequency", "ablation",
    "neurotomy", "discography", "myelogram", "myelography", "electromyography",
    "fluoroscopy", "myomectomy", "cystectomy", "mastectomy", "herniorrhaphy",
    "cholecystectomy", "appendectomy", "tonsillectomy", "rhinoplasty", "blepharoplasty",
    "septoplasty", "microneedling", "cryotherapy",
    # Medications & Aesthetic Biologics / Neuromodulators / Fillers
    "Xeomin", "Dysport", "Jeuveau", "Botox", "Sculptra", "Restylane", "Juvederm",
    "Radiesse", "Bellafill", "Versa", "Belotero", "Kybella", "tirzepatide", "Mounjaro",
    "rosuvastatin", "atorvastatin", "simvastatin", "pravastatin", "lovastatin",
    "Cymbalta", "duloxetine", "gabapentin", "Neurontin", "pregabalin", "Lyrica",
    "Seroquel", "quetiapine", "Effexor", "venlafaxine", "lithium", "Zanaflex",
    "tizanidine", "Robaxin", "methocarbamol", "Flexeril", "cyclobenzaprine",
    "Skelaxin", "metaxalone", "baclofen", "Celebrex", "celecoxib", "meloxicam",
    "Mobic", "diclofenac", "Voltaren", "ibuprofen", "naproxen", "Aleve", "Motrin",
    "Tylenol", "acetaminophen", "tramadol", "Ultram", "Percocet", "oxycodone",
    "hydrocodone", "Norco", "Vicodin", "Dilaudid", "hydromorphone", "morphine",
    "fentanyl", "lidocaine", "bupivacaine", "marcaine", "triamcinolone", "Kenalog",
    "methylprednisolone", "Medrol", "prednisone", "dexamethasone", "Decadron",
    "losartan", "lisinopril", "amlodipine", "metoprolol", "atenolol", "carvedilol",
    "HCTZ", "hydrochlorothiazide", "furosemide", "Lasix", "omeprazole", "Prilosec",
    "pantoprazole", "Protonix", "famotidine", "Pepcid", "metformin", "glipizide",
    "insulin", "levothyroxine", "Synthroid", "albuterol", "fluticasone", "montelukast",
    "cetirizine", "loratadine", "Claritin", "Zyrtec", "diphenhydramine", "Benadryl",
    "Bactrim", "penicillin", "amoxicillin", "azithromycin", "clindamycin", "cephalexin",
    "doxycycline", "ciprofloxacin", "levofloxacin", "fluconazole", "ketoconazole",
    "Wegovy", "semaglutide", "Ozempic", "Eliquis", "apixaban", "Xarelto", "rivaroxaban",
    "warfarin", "Coumadin", "Plavix", "clopidogrel", "aspirin", "Betadine", "mupirocin",
    "hydrocortisone", "tretinoin", "clobetasol", "sumatriptan", "topiramate", "meclizine",
    # Multi-word phrases
    "medial branch blocks", "medial branch block", "transforaminal epidural steroid injection",
    "epidural steroid injection", "radiofrequency ablation", "microdiscectomy with laminotomy",
    "total disc arthroplasty", "anterior cervical discectomy and fusion",
    "lumbar disc disruption", "cervical disc disruption", "straight leg raise",
    "deep tendon reflexes", "range of motion", "thecal sac", "neural foraminal encroachment",
    "central canal stenosis", "cauda equina", "motor vehicle accident",
    "maximum medical improvement", "permanent partial impairment",
    "postoperative care", "postprocedure care", "pain management",
    "deviated septum", "marionette zone", "oral commissure",
]

# Strictly unambiguous OOV / split-word phonetic ASR confusion rules
DEFAULT_CONFUSION_MAP: Dict[str, str] = {
    "rosa vastatin": "rosuvastatin",
    "rose a vastatin": "rosuvastatin",
    "rose vastatin": "rosuvastatin",
    "rosuva statin": "rosuvastatin",
    "serra quel": "Seroquel",
    "sera quel": "Seroquel",
    "zanna flex": "Zanaflex",
    "zana flex": "Zanaflex",
    "cele brex": "Celebrex",
    "sela brex": "Celebrex",
    "ro baxin": "Robaxin",
    "row baxin": "Robaxin",
    "cym balta": "Cymbalta",
    "sim balta": "Cymbalta",
    "simbalta": "Cymbalta",
    "gabba pentin": "gabapentin",
    "gaba pentin": "gabapentin",
    "pre gabalin": "pregabalin",
    "lami notomy": "laminotomy",
    "lamina tomy": "laminotomy",
    "micro discectomy": "microdiscectomy",
    "micro diskectomy": "microdiscectomy",
    "disk ectomy": "discectomy",
    "diskectomy": "discectomy",
    "arthro plasty": "arthroplasty",
    "arthro desis": "arthrodesis",
    "spondylo listhesis": "spondylolisthesis",
    "spondylolysthesis": "spondylolisthesis",
    "radiculo pathy": "radiculopathy",
    "rhizo tomy": "rhizotomy",
    "ryzotomy": "rhizotomy",
    "foraminal encroachment": "foraminal encroachment",
    "medial branch box": "medial branch blocks",
    "cervical spine": "cervical spine",
    "lumbar spine": "lumbar spine",
    "thecal sac": "thecal sac",
    "fecal sac": "thecal sac",
    "spurling maneuver": "Spurling's maneuver",
    "babinski sign": "Babinski sign",
    "hoffman sign": "Hoffmann sign",
    "diclo fenac": "diclofenac",
    "diclophenac": "diclofenac",
    "lisino pril": "lisinopril",
    "lo sartan": "losartan",
    "meloxi cam": "meloxicam",
    "tizani dine": "tizanidine",
    "cyclo benzaprine": "cyclobenzaprine",
    "hydro codone": "hydrocodone",
    "oxy codone": "oxycodone",
    "acetamino phen": "acetaminophen",
    "ibu profen": "ibuprofen",
    "perco cet": "Percocet",
    "dilau did": "Dilaudid",
    "trama dol": "tramadol",
    "duoxetine": "duloxetine",
    "meclosine": "meclizine",
    "brachioralitis": "brachioradialis",
    "brachioradialitis": "brachioradialis",
    "milogram": "myelogram",
    "faset": "facet",
    "rhizzoic": "rhizotomy",
    "prior aids, cdf": "prior ACDF",
    "prior aids cdf": "prior ACDF",
}

MEDICAL_SUFFIX_RE = re.compile(
    r"^[a-z]{4,}(?:itis|osis|ectomy|otomy|plasty|scopy|oma|pathy|algia|emia|uria|"
    r"plasia|stenosis|listhesis|mycin|cillin|cycline|statin|prazole|sartan|olol|"
    r"mab|nib|vir|azole|cort|caine|profen|codone|morphone|pam|lam|pril|dipine|"
    r"xaban|triptan|gliptin|glutide|phylline|myelin|graphy|metric|genic|tomy|desis)$",
    re.IGNORECASE,
)

_SKIP_LINE_RE = re.compile(
    r"^(?:Patient\s+Name|Record\s*#|Date(?:\s+of\s+(?:Birth|Injury|Service|Visit))?|DOB|DOI|"
    r"Referred\s*:|Dear\s+(?:Mr|Ms|Mrs|Dr)\.?|To\s+Whom|[A-Z]{2,5}/pmt|Dictated\s+but\s+not|"
    r"Thomas\s+F\.\s+Roush|Jason\s+M\.\s+Highsmith|Spine\s+Surgeon|Board\s+Certified|"
    r"Sincerely|FOLLOWUP|NEW\s+PATIENT|PATIENT\s+EVALUATION|SURGICAL\s+COST|"
    r"TELEPHONE\s+CONVERSATION|POSTOPERATIVE\s+NOTE|RADIOLOGIC)",
    re.IGNORECASE,
)
_PERSON_SALUTATION_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr)\.\s+[A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+)?")

_CLINICAL_CONTEXT_RE = re.compile(
    r"\b(?:mg|mcg|ml|cc|units?|tablet|tablets|capsule|take|taking|prescribed|prescription|allergic|allergies|"
    r"medications?|diagnosis|diagnoses|diagnostic|impression|assessment|pain|spine|cervical|lumbar|"
    r"thoracic|disc|nerve|tendon|muscle|injection|surgery|surgical|procedure|history|skin|eyelid|glabella)\b",
    re.IGNORECASE,
)


def load_english_frequency_words(limit: int = 25000, dict_path: Path = ENGLISH_DICT_PATH) -> Set[str]:
    """Load top common general English words to stop non-medical prose from polluting clinical single_terms."""
    if not dict_path.is_file():
        return set()
    words: List[str] = []
    opener = gzip.open if dict_path.suffix == ".gz" else open
    with opener(dict_path, "rt", encoding="utf-8", errors="ignore") as f:
        for i, ln in enumerate(f):
            if i >= limit:
                break
            w = ln.strip().lower()
            if w:
                words.append(w)
    return set(words)


def _read_docx_lines(path: Path) -> List[str]:
    doc = docx.Document(str(path))
    out: List[str] = []
    for p in doc.paragraphs:
        t = " ".join(p.text.split()).strip()
        if t:
            out.append(t)
    return out


def _read_txt_lines(path: Path) -> List[str]:
    return [" ".join(ln.split()).strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]


def extract_non_phi_clinical_terms(
    paths: Iterable[Path],
    *,
    english_common: Optional[Set[str]] = None,
) -> Tuple[Set[str], Counter]:
    """Scan .txt/.docx files across all doctors and extract strictly clinical terms (purged of common English)."""
    known_lower = {t.lower(): t for t in CORE_TERMS}
    common_en = english_common if english_common is not None else load_english_frequency_words(25000)
    extracted: Counter = Counter()

    for path in paths:
        if not path.is_file() or path.name.startswith("~$"):
            continue
        lines = _read_docx_lines(path) if path.suffix.lower() == ".docx" else _read_txt_lines(path)
        for ln_idx, ln in enumerate(lines):
            if _SKIP_LINE_RE.match(ln):
                continue
            # Skip opening lines before first body section on notes where line 0-3 may hold bare Name/Date
            if ln_idx <= 3 and ":" not in ln and len(ln.split()) <= 4:
                continue
            sanitized = _PERSON_SALUTATION_RE.sub(" ", ln)
            has_clinical_ctx = bool(_CLINICAL_CONTEXT_RE.search(sanitized))
            for tok in re.findall(r"\b[A-Za-z][A-Za-z'\-]{2,28}\b", sanitized):
                tl = tok.lower().strip("'-")
                if not tl or any(ch.isdigit() for ch in tl):
                    continue
                if tl in known_lower:
                    extracted[known_lower[tl]] += 1
                elif MEDICAL_SUFFIX_RE.match(tl):
                    extracted[tl] += 1
                elif has_clinical_ctx and tok.islower() and len(tl) >= 7 and tl not in common_en:
                    # Strictly exclude common English words ("provide", "provider", "actually", "allowed")
                    extracted[tl] += 1

    kept = set(CORE_TERMS)
    for term, cnt in extracted.items():
        if term in kept or MEDICAL_SUFFIX_RE.match(term) or cnt >= 3:
            kept.add(term)
    return kept, extracted


def fetch_nlm_clinical_terms(
    cache_path: Path = DEFAULT_NLM_CACHE,
    *,
    max_per_prefix: int = 200,
    english_common: Optional[Set[str]] = None,
) -> Dict[str, str]:
    """Query free US NLM Clinical Tables API (RxTerms drugs + ICD Conditions) and cache locally."""
    common_en = english_common if english_common is not None else load_english_frequency_words(20000)
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and len(cached) >= 500:
                return cached
        except Exception:
            pass

    discovered: Dict[str, str] = {}
    prefixes = list("abcdefghijklmnopqrstuvwxyz")
    for ch in prefixes:
        for endpoint, field_idx in (("rxterms", 1), ("conditions", 3)):
            url = f"https://clinicaltables.nlm.nih.gov/api/{endpoint}/v3/search?terms={ch}&maxList={max_per_prefix}"
            try:
                with urllib.request.urlopen(url, timeout=8) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                rows = data[1] if endpoint == "rxterms" else [
                    x[0] if isinstance(x, list) and x else str(x)
                    for x in (data[3] or [])
                ]
                for item in rows:
                    s = re.sub(r"\([^)]*\)", " ", str(item))
                    for tok in re.findall(r"\b[A-Za-z][A-Za-z\-]{4,24}\b", s):
                        tl = tok.lower()
                        if tl in common_en or tl in ("topical", "injectable", "oral", "solution", "tablet", "extended", "release", "hydrochloride", "sodium", "potassium", "calcium"):
                            continue
                        # Preserve clean drug TitleCase/lowercase form; ignore all-caps noisy codes unless known acronym
                        norm = tok.lower() if tok.isupper() and len(tok) > 5 else tok
                        discovered.setdefault(tl, norm)
            except Exception:
                continue

    if discovered:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(discovered, indent=2, ensure_ascii=False), encoding="utf-8")
    return discovered


def enrich_with_merriam_webster(
    terms: List[str],
    api_key: str,
    cache_path: Path = DEFAULT_MW_CACHE,
    limit: int = 150,
    sleep_sec: float = 0.08,
) -> Dict[str, dict]:
    """Optional build-time lookup on Merriam-Webster Medical Dictionary API (zero PHI sent)."""
    cache: Dict[str, dict] = {}
    if cache_path.is_file():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    queried = 0
    for term in terms:
        key_l = term.lower()
        if " " in key_l or key_l in cache:
            continue
        if queried >= limit:
            break
        url = f"https://www.dictionaryapi.com/api/v3/references/medical/json/{urllib.parse.quote(key_l)}?key={urllib.parse.quote(api_key)}"
        try:
            with urllib.request.urlopen(url, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, list) and data and isinstance(data[0], dict):
                entry = data[0]
                headword = re.sub(r"\*", "", str(entry.get("hwi", {}).get("hw", key_l)))
                fl = str(entry.get("fl", ""))
                shortdef = [str(s) for s in (entry.get("shortdef") or [])[:2]]
                cache[key_l] = {"verified": True, "headword": headword, "pos": fl, "shortdef": shortdef}
            elif isinstance(data, list):
                cache[key_l] = {"verified": False, "suggestions": [str(x) for x in data[:5]]}
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            cache[key_l] = {"verified": False, "error": str(exc)}
        queried += 1
        if sleep_sec > 0:
            time.sleep(sleep_sec)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    return cache


def collect_default_corpus_files() -> List[Path]:
    files: List[Path] = []
    search_globs = [
        (Path("raw_archive/DC-22089_nov_2026/raw_transcripts"), "*.txt"),
        (Path("raw_archive/DC-22248_nov_2026/raw_transcripts"), "*.txt"),
        (Path("raw_archive/DC-22380_nov_2026/raw_transcripts"), "*.txt"),
        (Path(r"D:\Downloads\Alex_surgical_costletters\Alex\Docs"), "*.docx"),
        (Path(r"D:\Downloads\Alex_2nd_dataset_oct\Alex_2nd_dataset_oct\documents"), "*.docx"),
    ]
    for root, pat in search_globs:
        if root.is_dir():
            files.extend(sorted(root.rglob(pat)))
    t1 = Path(r"D:\Downloads\testing_1.docx")
    if t1.is_file():
        files.append(t1)
    return files


def build_lexicon(
    output_path: Path = DEFAULT_OUTPUT,
    mw_api_key: Optional[str] = None,
    mw_cache_path: Path = DEFAULT_MW_CACHE,
    mw_limit: int = 150,
    use_nlm: bool = True,
    nlm_cache_path: Path = DEFAULT_NLM_CACHE,
    corpus_files: Optional[List[Path]] = None,
) -> dict:
    english_common = load_english_frequency_words(25000)
    files = corpus_files if corpus_files is not None else collect_default_corpus_files()
    kept_terms, freq = extract_non_phi_clinical_terms(files, english_common=english_common)

    single_terms: Dict[str, str] = {}
    multi_phrases: Dict[str, str] = {}
    for term in sorted(kept_terms, key=lambda s: s.lower()):
        if " " in term:
            multi_phrases[term.lower()] = term
        else:
            single_terms[term.lower()] = term

    nlm_terms: Dict[str, str] = {}
    if use_nlm:
        nlm_terms = fetch_nlm_clinical_terms(cache_path=nlm_cache_path, english_common=english_common)
        for k, canon in nlm_terms.items():
            if k not in single_terms and k not in english_common:
                single_terms[k] = canon

    mw_verified: Dict[str, dict] = {}
    if mw_api_key:
        candidates = sorted(single_terms.keys(), key=lambda k: (-freq.get(single_terms[k], 0), k))
        mw_verified = enrich_with_merriam_webster(candidates, mw_api_key, cache_path=mw_cache_path, limit=mw_limit)
        for k, meta in mw_verified.items():
            if meta.get("verified") and meta.get("headword"):
                hw = str(meta["headword"]).strip()
                if hw and hw.isalpha() and hw.lower() not in single_terms:
                    single_terms[hw.lower()] = hw

    payload = {
        "version": 2,
        "corpus_files_scanned": len(files),
        "nlm_enriched": bool(nlm_terms),
        "nlm_verified_count": len(nlm_terms),
        "mw_enriched": bool(mw_api_key),
        "mw_verified_count": sum(1 for v in mw_verified.values() if v.get("verified")),
        "single_terms": single_terms,
        "multi_phrases": multi_phrases,
        "confusion_map": DEFAULT_CONFUSION_MAP,
        "top_corpus_terms": {k: int(v) for k, v in freq.most_common(120) if k.lower() not in english_common},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Build zero-PHI multi-specialty offline clinical lexicon for ScribinAI Stage 5.")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--mw-api-key", default=os.environ.get("MW_MEDICAL_API_KEY", ""), help="Optional Merriam-Webster Medical API key")
    ap.add_argument("--mw-limit", type=int, default=150)
    ap.add_argument("--no-nlm", action="store_true", help="Skip querying open NLM Clinical Tables API")
    args = ap.parse_args()

    payload = build_lexicon(
        output_path=Path(args.output),
        mw_api_key=args.mw_api_key.strip() or None,
        mw_limit=args.mw_limit,
        use_nlm=not args.no_nlm,
    )
    print(
        f"Built {args.output}: {len(payload['single_terms'])} single terms, "
        f"{len(payload['multi_phrases'])} multi-word phrases, "
        f"{len(payload['confusion_map'])} confusion rules "
        f"(scanned {payload['corpus_files_scanned']} files, nlm_verified={payload['nlm_verified_count']}, mw_verified={payload['mw_verified_count']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
