"""
build_medical_lexicon.py: Build a zero-PHI, offline clinical lexicon for Stage 5 repair.

Combines:
  1. Curated US spine/orthopedics/neurology/dermatology/pharmacology vocabulary + common ASR split/phonetic confusions.
  2. Verified clinical terms & multi-word procedure/diagnosis phrases mined from non-PHI body text
     (explicitly stripping Patient Name, Record #, DOB, DOI, salutations, and signature blocks).
  3. Optional Merriam-Webster Medical Dictionary API enrichment (--mw-api-key or MW_MEDICAL_API_KEY)
     applied strictly to de-identified clinical candidate tokens and cached locally.

Outputs:
  lexicon/medical_lexicon.json  (loaded in <5 ms at inference time; zero PHI sent externally)

Usage:
    python build_medical_lexicon.py
    python build_medical_lexicon.py --mw-api-key YOUR_KEY --mw-limit 200
"""
from __future__ import annotations

import argparse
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

# Curated core medical terms: spine/neurology/orthopedics/medications/dermatology/general clinic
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
    # Clinical exam maneuvers & signs
    "Hoffmann", "Babinski", "Spurling", "Spurling's", "Lhermitte", "Lhermitte's",
    "FABER", "FABER's", "FADIR", "Phalen", "Tinel", "McMurray", "Lachman", "Hawkins",
    "Neer", "O'Brien", "Romberg", "normocephalic", "atraumatic", "afebrile", "supple",
    "nontender", "nondistended", "photophobia", "diplopia", "tinnitus", "hemoptysis",
    "polyphagia", "polydipsia", "polyuria", "glycosuria", "pruritus", "erythema",
    "lymphadenopathy", "suboccipital", "occipital", "myofascial",
    # Procedures & Surgeries
    "discectomy", "microdiscectomy", "laminotomy", "laminectomy", "laminoplasty",
    "foraminotomy", "arthroplasty", "arthrodesis", "arthroscopy", "rhizotomy",
    "corpectomy", "osteotomy", "kyphoplasty", "vertebroplasty", "meniscectomy",
    "chondroplasty", "decompression", "fusion", "hardware", "instrumentation",
    "transforaminal", "interlaminar", "caudal", "radiofrequency", "ablation",
    "neurotomy", "discography", "myelogram", "myelography", "electromyography",
    "fluoroscopy", "myomectomy", "cystectomy", "mastectomy", "herniorrhaphy",
    "cholecystectomy", "appendectomy", "tonsillectomy",
    # Medications (Rx + OTC common in spine/pain/primary care)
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
    "Wegovy", "semaglutide", "Ozempic", "Mounjaro", "Eliquis", "apixaban",
    "Xarelto", "rivaroxaban", "warfarin", "Coumadin", "Plavix", "clopidogrel",
    "aspirin", "Betadine", "mupirocin", "hydrocortisone", "triamcinolone",
    "tretinoin", "clobetasol", "aspirin", "naproxen", "sumatriptan", "topiramate",
    # Multi-word phrases
    "medial branch blocks", "medial branch block", "transforaminal epidural steroid injection",
    "epidural steroid injection", "radiofrequency ablation", "microdiscectomy with laminotomy",
    "total disc arthroplasty", "anterior cervical discectomy and fusion",
    "lumbar disc disruption", "cervical disc disruption", "straight leg raise",
    "deep tendon reflexes", "range of motion", "thecal sac", "neural foraminal encroachment",
    "central canal stenosis", "cauda equina", "motor vehicle accident",
    "maximum medical improvement", "permanent partial impairment",
    "postoperative care", "postprocedure care", "pain management",
]

# Known multi-word or unambiguous phonetic ASR split/garble pairs (safe deterministic lexicon map)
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

# Clinical suffixes used to recognize genuine domain words from corpus bodies safely
MEDICAL_SUFFIX_RE = re.compile(
    r"^[a-z]{4,}(?:itis|osis|ectomy|otomy|plasty|scopy|oma|pathy|algia|emia|uria|"
    r"plasia|stenosis|listhesis|mycin|cillin|cycline|statin|prazole|sartan|olol|"
    r"mab|nib|vir|azole|cort|caine|profen|codone|morphone|pam|lam|pril|dipine|"
    r"xaban|triptan|gliptin|glutide|phylline|myelin|graphy|metric|genic|tomy|desis)$",
    re.IGNORECASE,
)

# Header & signature lines that may contain PHI or doctor/staff metadata -> always skip during extraction
_SKIP_LINE_RE = re.compile(
    r"^(?:Patient\s+Name|Record\s*#|Date(?:\s+of\s+(?:Birth|Injury|Service|Visit))?|DOB|DOI|"
    r"Dear\s+(?:Mr|Ms|Mrs|Dr)\.?|To\s+Whom|[A-Z]{2,5}/pmt|Dictated\s+but\s+not|"
    r"Thomas\s+F\.\s+Roush|Jason\s+M\.\s+Highsmith|Spine\s+Surgeon|Board\s+Certified|"
    r"Sincerely|FOLLOWUP|NEW\s+PATIENT|PATIENT\s+EVALUATION|SURGICAL\s+COST|"
    r"TELEPHONE\s+CONVERSATION|POSTOPERATIVE\s+NOTE|RADIOLOGIC)",
    re.IGNORECASE,
)
_PERSON_SALUTATION_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr)\.\s+[A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+)?")

# Clinical context clues: only admit non-suffix corpus words when appearing near clinical words/doses
_CLINICAL_CONTEXT_RE = re.compile(
    r"\b(?:mg|mcg|ml|tablet|tablets|capsule|take|taking|prescribed|prescription|allergic|allergies|"
    r"medications?|diagnosis|diagnoses|diagnostic|impression|assessment|pain|spine|cervical|lumbar|"
    r"thoracic|disc|nerve|tendon|muscle|injection|surgery|surgical|procedure|history)\b",
    re.IGNORECASE,
)

_COMMON_STOPWORDS = {
    "about", "above", "according", "across", "activities", "activity", "adhering", "advised",
    "after", "again", "against", "almost", "along", "already", "also", "although", "always",
    "among", "another", "answered", "approx", "approximately", "around", "asked", "associated",
    "because", "before", "began", "below", "benefits", "better", "between", "both", "brought",
    "called", "cannot", "changes", "chief", "cleared", "comes", "comfortable", "compared",
    "complain", "complained", "complaining", "complains", "complaint", "complaints", "complete",
    "completely", "concern", "condition", "conditions", "consider", "considered", "constant",
    "contact", "continue", "continued", "continues", "continuing", "could", "current", "currently",
    "daily", "dated", "dates", "described", "describes", "discussed", "doing", "down", "during",
    "either", "else", "emphasis", "encouraged", "enough", "entire", "especially", "estimated",
    "evaluated", "evaluation", "every", "everything", "exam", "examination", "example", "except",
    "exercise", "exercises", "experienced", "experiencing", "explained", "feel", "feeling", "feels",
    "female", "fields", "findings", "first", "following", "followup", "follow", "found", "from",
    "further", "general", "getting", "given", "global", "going", "good", "greater", "grossly",
    "happened", "having", "head", "helped", "helps", "here", "herself", "himself", "history",
    "home", "hospital", "hours", "however", "immediately", "important", "improved", "improvement",
    "improving", "include", "includes", "including", "increased", "increases", "increasing",
    "informed", "initial", "initially", "injured", "injuries", "injury", "intact", "interim",
    "into", "involved", "issue", "issues", "just", "keep", "kept", "known", "last", "later",
    "least", "left", "less", "letter", "level", "levels", "light", "limited", "long", "longer",
    "looked", "looking", "loss", "lower", "made", "main", "mainly", "maintained", "making",
    "male", "managed", "management", "many", "medical", "medicine", "medicines", "mild",
    "moderate", "months", "more", "moreover", "most", "motor", "much", "multiple", "must",
    "name", "near", "nearly", "necessary", "neck", "need", "needed", "needs", "negative",
    "neither", "never", "next", "nice", "night", "none", "normal", "normally", "notably",
    "note", "noted", "notes", "nothing", "noticed", "number", "occasionally", "office",
    "often", "okay", "once", "only", "onto", "opinion", "option", "options", "order",
    "other", "otherwise", "our", "outcome", "outside", "over", "overall", "pain", "part",
    "participate", "participated", "participating", "particular", "past", "patient", "patients",
    "pending", "people", "performed", "perhaps", "period", "persistent", "person", "physical",
    "plan", "please", "point", "points", "position", "positive", "possibility", "possible",
    "present", "presently", "presents", "pressure", "previous", "primarily", "prior",
    "private", "probability", "problem", "problems", "proceed", "proceeding", "program",
    "provide", "provided", "provides", "questions", "quite", "rather", "reached", "reaching",
    "really", "reason", "reasonable", "received", "recommend", "recommended", "record",
    "referred", "reference", "regarding", "regards", "regular", "related", "released",
    "relief", "remain", "remained", "remaining", "remains", "repeat", "repeated", "report",
    "reported", "reports", "requesting", "resolved", "respect", "rest", "restrained",
    "result", "results", "return", "returned", "returning", "returns", "review", "reviewed",
    "right", "risk", "risks", "routine", "same", "scheduled", "second", "secondary", "seems",
    "seen", "send", "sending", "sensation", "sense", "several", "severe", "shall", "should",
    "show", "showed", "shows", "side", "sides", "significant", "significantly", "similar",
    "simple", "since", "single", "sitting", "slightly", "small", "some", "someone", "something",
    "sometimes", "somewhat", "sooner", "sorry", "spoke", "stable", "stand", "standing",
    "started", "state", "stated", "states", "status", "still", "stood", "stopped", "strength",
    "strengthening", "study", "subjective", "substantial", "such", "sudden", "summary",
    "sure", "symptoms", "system", "systems", "take", "taken", "taking", "talk", "talked",
    "talking", "tell", "telling", "temporary", "than", "thank", "that", "their", "them",
    "then", "there", "therefore", "these", "they", "thing", "things", "think", "this",
    "those", "though", "three", "through", "throughout", "thus", "time", "times", "today",
    "together", "told", "took", "toward", "towards", "treated", "treatment", "tried",
    "true", "trying", "twice", "under", "understand", "understood", "unchanged", "undergo",
    "undergoing", "undergone", "until", "upon", "upper", "used", "using", "usually",
    "various", "vehicle", "versus", "very", "visit", "visitation", "wait", "waiting",
    "walk", "walked", "walking", "want", "wanted", "wants", "week", "weeks", "weight",
    "well", "were", "what", "whatever", "when", "whenever", "where", "whereas", "whether",
    "which", "while", "whole", "whom", "whose", "will", "with", "within", "without",
    "work", "working", "worse", "would", "year", "years", "your", "yourself",
    # Cities / months / days / misc non-clinical proper words
    "january", "february", "march", "april", "june", "july", "august", "september",
    "october", "november", "december", "monday", "tuesday", "wednesday", "thursday",
    "friday", "saturday", "sunday", "florida", "orlando", "connecticut", "carolina",
    "palm", "beach", "cleveland", "bethesda", "miami", "hollywood", "fort", "lauderdale",
}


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


def extract_non_phi_clinical_terms(paths: Iterable[Path]) -> Tuple[Set[str], Counter]:
    """Scan .txt/.docx files and extract strictly non-PHI medical terms and frequencies."""
    known_lower = {t.lower(): t for t in CORE_TERMS}
    extracted: Counter = Counter()

    for path in paths:
        if not path.is_file() or path.name.startswith("~$"):
            continue
        lines = _read_docx_lines(path) if path.suffix.lower() == ".docx" else _read_txt_lines(path)
        for ln in lines:
            if _SKIP_LINE_RE.match(ln):
                continue
            # Strip person salutations like "Dr. Riley" or "Ms. Midcap" before scanning tokens
            sanitized = _PERSON_SALUTATION_RE.sub(" ", ln)
            has_clinical_ctx = bool(_CLINICAL_CONTEXT_RE.search(sanitized))
            for tok in re.findall(r"\b[A-Za-z][A-Za-z'\-]{3,28}\b", sanitized):
                tl = tok.lower().strip("'-")
                if not tl or tl in _COMMON_STOPWORDS or any(ch.isdigit() for ch in tl):
                    continue
                if tl in known_lower:
                    extracted[known_lower[tl]] += 1
                elif MEDICAL_SUFFIX_RE.match(tl):
                    extracted[tl] += 1
                elif has_clinical_ctx and tok.islower() and len(tl) >= 6:
                    # Only admit lowercase frequent clinical context words (never capitalized patient/street names)
                    extracted[tl] += 1

    # Keep corpus-mined terms that appear >= 2 times (unless already in CORE_TERMS or suffix-matched)
    kept = set(CORE_TERMS)
    for term, cnt in extracted.items():
        if term in kept or MEDICAL_SUFFIX_RE.match(term) or cnt >= 3:
            kept.add(term)
    return kept, extracted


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
        (Path("raw_archive"), "*.txt"),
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
    corpus_files: Optional[List[Path]] = None,
) -> dict:
    files = corpus_files if corpus_files is not None else collect_default_corpus_files()
    kept_terms, freq = extract_non_phi_clinical_terms(files)

    single_terms: Dict[str, str] = {}
    multi_phrases: Dict[str, str] = {}
    for term in sorted(kept_terms, key=lambda s: s.lower()):
        if " " in term:
            multi_phrases[term.lower()] = term
        else:
            single_terms[term.lower()] = term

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
        "version": 1,
        "corpus_files_scanned": len(files),
        "mw_enriched": bool(mw_api_key),
        "mw_verified_count": sum(1 for v in mw_verified.values() if v.get("verified")),
        "single_terms": single_terms,
        "multi_phrases": multi_phrases,
        "confusion_map": DEFAULT_CONFUSION_MAP,
        "top_corpus_terms": {k: int(v) for k, v in freq.most_common(120)},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Build zero-PHI offline clinical lexicon for ScribinAI Stage 5.")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--mw-api-key", default=os.environ.get("MW_MEDICAL_API_KEY", ""), help="Optional Merriam-Webster Medical API key")
    ap.add_argument("--mw-limit", type=int, default=150, help="Max new terms to query from Merriam-Webster")
    args = ap.parse_args()

    payload = build_lexicon(
        output_path=Path(args.output),
        mw_api_key=args.mw_api_key.strip() or None,
        mw_limit=args.mw_limit,
    )
    print(
        f"Built {args.output}: {len(payload['single_terms'])} single terms, "
        f"{len(payload['multi_phrases'])} multi-word phrases, "
        f"{len(payload['confusion_map'])} confusion rules "
        f"(scanned {payload['corpus_files_scanned']} files, mw_verified={payload['mw_verified_count']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
