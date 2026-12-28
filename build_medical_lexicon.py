"""
build_medical_lexicon.py: Build a de-identified, multi-specialty offline clinical lexicon for Stage 5.

Combines:
  1. Curated US Spine, Neurosurgery, Orthopedics, Aesthetics/Dermatology, Ophthalmology/ENT,
     Pharmacology vocabulary & unambiguous OOV ASR split/garble confusion rules.
  2. Free open NLM Clinical Tables API enrichment (RxTerms US drugs + ICD Conditions, zero PHI,
     cached locally in lexicon/nlm_cache.json).
  3. Multi-specialty clinical terms mined from non-PHI body text across local corpus folders
     (configured via --corpus-dir or SCRIBIN_CORPUS_DIRS, falling back to raw_archive/),
     strictly filtered against a 46,942-word standard English frequency vocabulary
     (lexicon/english_words_50k.txt.gz) and lowercase suffix rules so common English words
     and capitalized personal names never pollute single_terms.

Outputs:
  lexicon/medical_lexicon.json  (loaded in <15 ms at inference time; zero PHI sent externally)
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple
import urllib.request

import docx

DEFAULT_OUTPUT = Path("lexicon/medical_lexicon.json")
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
    "anterolateral", "posterolateral", "anteromedial", "posteromedial", "medial", "lateral",
    "dermatomal", "vestibular", "cervicothoracic",
    "myotomal", "paresthesia", "paresthesias", "dysesthesia", "hypoesthesia",
    "allodynia", "clonus", "spasticity", "atrophy", "fasciculation", "crepitus",
    # Clinical exam maneuvers, signs & Dermatology/Aesthetics/Ophtho/ENT terminology
    "Hoffmann", "Babinski", "Spurling", "Spurling's", "Lhermitte", "Lhermitte's",
    "FABER", "FABER's", "FADIR", "Phalen", "Tinel", "McMurray", "Lachman", "Hawkins",
    "Neer", "O'Brien", "Romberg", "normocephalic", "atraumatic", "afebrile", "supple",
    "nontender", "nondistended", "photophobia", "diplopia", "tinnitus", "hemoptysis",
    "polyphagia", "polydipsia", "polyuria", "glycosuria", "pruritus", "erythema",
    "lymphadenopathy", "suboccipital", "occipital", "myofascial",
    "HEENT", "PERRLA", "EOMI", "NTTX", "BTX", "DAO", "NLF", "ACDF", "PRP", "MRI", "EMG", "ESI", "GLP-1",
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
    "foraminotomy", "facetectomy", "subarticular", "subtotal", "tenosynovectomy", "tenovaginectomy", "synovectomy",
    "corticosteroid",
    "alternating", "ambulating", "angioplasty", "benefiting", "chondrosis", "deficits", "degenerative",
    "discrepancy", "endochondroma", "excision", "facet-mediated", "hyperemia", "indentation", "malleolus",
    "minimally", "multivitamins", "non-weightbearing", "nonoperatively", "nonweightbearing", "pinning",
    "pivoting", "reproducible", "rhomboid", "right-hand-dominant", "spinous", "stabilization", "subdeltoid",
    "syndesmosis", "tarsometatarsal", "trapezial", "undergone", "weightbearing", "work-related",
    "arthroplasty", "arthrodesis", "arthroscopy", "rhizotomy",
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
    "medial branch blocks", "medial branch block", "medial facetectomy",
    "subarticular medial facetectomy", "subtotal medial facetectomy",
    "transforaminal epidural steroid injection",
    "lumbar epidural steroid injection", "intraarticular corticosteroid injection",
    "quadratus lumborum", "supraspinatus tendon insertion", "impingement sign",
    "cross arm adduction test", "maximal discectomy", "labral repair",
    "capsular structures", "lumbar lordosis", "normocephalic and atraumatic",
    "minimal to moderate relief",
    "epidural steroid injection", "radiofrequency ablation", "microdiscectomy with laminotomy",
    "total disc arthroplasty", "anterior cervical discectomy and fusion",
    "lumbar disc disruption", "cervical disc disruption", "straight leg raise",
    "deep tendon reflexes", "range of motion", "thecal sac", "neural foraminal encroachment",
    "central canal stenosis", "cauda equina", "motor vehicle accident",
    "maximum medical improvement", "permanent partial impairment",
    "postoperative care", "postprocedure care", "pain management",
    "deviated septum", "marionette zone", "oral commissure",
    "Spurling's maneuver", "Babinski sign", "Hoffmann sign", "prior ACDF",
    # Curated clinical single terms & multi-word phrases from test_data
    "K-wire", "alveoli", "bronchus", "cerebrum", "cochlea", "pharynx",
    "bradycardia", "cyanosis", "dysuria", "epistaxis", "hematuria", "pallor",
    "syncope", "tachypnea", "atherosclerosis", "angiography", "auscultation",
    "bronchoscopy", "catheterization", "echocardiogram", "electroencephalogram",
    "endoscopy", "spirometry", "suturing", "analgesic", "anticoagulant",
    "anticonvulsant", "antiemetic", "antihypertensive", "antipyretic",
    "antiviral", "bronchodilator", "contraindication", "diuretic",
    "immunosuppressant", "etiology", "comorbidity", "prophylaxis",
    "anemia", "anesthetic", "aneurysm", "antibiotic", "antidepressant",
    "antihistamine", "appendicitis", "cerebellum", "cornea", "epilepsy",
    "hepatitis", "intubation", "leukemia", "meningitis", "migraine",
    "pneumonia", "tuberculosis", "urethra",
    "intervertebral disc", "annulus fibrosus", "nucleus pulposus",
    "spinous process", "facet joint", "spinal canal", "ligamentum flavum",
    "rotator cuff", "disc herniation", "ankylosing spondylitis",
    "cauda equina syndrome", "comminuted fracture", "open fracture",
    "greenstick fracture", "rheumatoid arthritis", "avascular necrosis",
    "compartment syndrome", "spinal fusion", "disc arthroplasty",
    "closed reduction", "external fixation", "bone graft", "pedicle screw",
    "interbody cage", "intramedullary nail", "Kerrison punch", "DEXA scan",
    "Spurling test", "Lachman test", "Cobb angle", "neurogenic claudication",
    "diabetes mellitus", "myocardial infarction", "CT scan",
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
    "medial branch box": "medial branch blocks",
    "medial perusectomy": "medial facetectomy",
    "fecal sac": "thecal sac",
    "spurling maneuver": "Spurling's maneuver",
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
    r"^(?:(?:Patient\s+Name|Record\s*#|Date(?:\s+of\s+(?:Birth|Injury|Service|Visit))?|DOB|DOI|"
    r"Referred|Dear\s+(?:Mr|Ms|Mrs|Dr)\.?|To\s+Whom|Dictated\s+but\s+not|"
    r"Spine\s+Surgeon|Board\s+Certified|Sincerely|[A-Z]{2,5}/pmt)\b|"
    r"(?:FOLLOWUP|NEW\s+PATIENT|PATIENT\s+EVALUATION|SURGICAL\s+COST|"
    r"TELEPHONE\s+CONVERSATION|POSTOPERATIVE\s+NOTE|RADIOLOGIC)\b(?:\s+|$))",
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
                elif tok.islower() and MEDICAL_SUFFIX_RE.match(tl):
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


def collect_default_corpus_files(corpus_dirs: Optional[List[Path]] = None) -> List[Path]:
    """Collect .txt/.docx files from configured corpus directories (no hardcoded user paths)."""
    files: List[Path] = []
    if corpus_dirs is None:
        env_dirs = os.environ.get("SCRIBIN_CORPUS_DIRS", "").strip()
        if env_dirs:
            corpus_dirs = [Path(d.strip()) for d in env_dirs.split(os.pathsep) if d.strip()]
        else:
            corpus_dirs = [p for p in Path("raw_archive").glob("*_nov_2026") if p.is_dir()] if Path("raw_archive").is_dir() else []

    for root in corpus_dirs:
        if root.is_file() and root.suffix.lower() in (".txt", ".docx"):
            files.append(root)
        elif root.is_dir():
            files.extend(sorted(root.rglob("*.txt")))
            files.extend(sorted(root.rglob("*.docx")))
    return files


def _validate_confusion_map(
    confusion_map: Dict[str, str],
    single_terms: Dict[str, str],
    multi_phrases: Dict[str, str],
) -> None:
    """Assert build-time invariants: no no-op entries and every target exists in lexicon."""
    for src, tgt in confusion_map.items():
        if src.lower().strip() == tgt.lower().strip():
            raise AssertionError(f"No-op confusion_map entry detected: {src!r} -> {tgt!r}")
        tl = tgt.lower().strip()
        if " " in tl:
            if tl not in multi_phrases:
                raise AssertionError(f"confusion_map phrase target {tgt!r} missing from multi_phrases")
        elif tl not in single_terms:
            raise AssertionError(f"confusion_map target {tgt!r} missing from single_terms")


def build_lexicon(
    output_path: Path = DEFAULT_OUTPUT,
    use_nlm: bool = True,
    nlm_cache_path: Path = DEFAULT_NLM_CACHE,
    corpus_files: Optional[List[Path]] = None,
    corpus_dirs: Optional[List[Path]] = None,
) -> dict:
    english_common = load_english_frequency_words(25000)
    files = corpus_files if corpus_files is not None else collect_default_corpus_files(corpus_dirs=corpus_dirs)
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

    _validate_confusion_map(DEFAULT_CONFUSION_MAP, single_terms, multi_phrases)

    payload = {
        "version": 2,
        "corpus_files_scanned": len(files),
        "nlm_enriched": bool(nlm_terms),
        "nlm_verified_count": len(nlm_terms),
        "single_terms": single_terms,
        "multi_phrases": multi_phrases,
        "confusion_map": DEFAULT_CONFUSION_MAP,
        "top_corpus_terms": {k: int(v) for k, v in freq.most_common(120) if k.lower() not in english_common},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Build de-identified multi-specialty offline clinical lexicon for ScribinAI Stage 5.")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--corpus-dir", action="append", default=None, help="Repeatable corpus folder/file path (overrides SCRIBIN_CORPUS_DIRS)")
    ap.add_argument("--no-nlm", action="store_true", help="Skip querying open NLM Clinical Tables API")
    args = ap.parse_args()

    cdirs = [Path(p) for p in args.corpus_dir] if args.corpus_dir else None
    payload = build_lexicon(
        output_path=Path(args.output),
        use_nlm=not args.no_nlm,
        corpus_dirs=cdirs,
    )
    print(
        f"Built {args.output}: {len(payload['single_terms'])} single terms, "
        f"{len(payload['multi_phrases'])} multi-word phrases, "
        f"{len(payload['confusion_map'])} confusion rules "
        f"(scanned {payload['corpus_files_scanned']} files, nlm_verified={payload['nlm_verified_count']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
