"""
compare_web.py: Local, HIPAA-safe Word-by-Word Transcript Comparison Web App (Python + FastAPI + HTML).

Runs strictly on http://127.0.0.1:8050 with ZERO external API calls or disk persistence.
Supports pasting text OR uploading .txt / .docx / .md files for:
  - Actual / Reference Transcript
  - Model Output Transcript

Computes:
  * Word-level WER (%), Word Accuracy (%), CER (%), Substitutions / Deletions / Insertions
  * Numbers Accuracy (%) and Medical Terminology Accuracy (%) via ScribinAI's clinical patterns
  * Color-coded Side-by-Side diff, Unified inline diff, and filterable Error Table with CSV export

Usage:
  python compare_web.py
  # or custom port:
  python compare_web.py --port 8050
"""
from __future__ import annotations

import argparse
import csv
import difflib
import html
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response

try:
    import docx  # python-docx
except ImportError:
    docx = None

from eval_metrics import _extract_clinical_tokens, _extract_non_date_numbers, _multiset_recall

LEXICON_PATH = Path("lexicon/medical_lexicon.json")
app = FastAPI(title="ScribinAI Word Compare", docs_url=None, redoc_url=None)


def _load_clinical_terms() -> set[str]:
    terms: set[str] = set()
    if LEXICON_PATH.is_file():
        try:
            data = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
            for t in data.get("single_terms", []):
                terms.add(str(t).lower())
        except Exception:
            pass
    return terms


_CLINICAL_TERMS = _load_clinical_terms()


def extract_text_from_upload(filename: str, content: bytes) -> str:
    """Extract plain text from .txt, .md, or .docx uploads strictly in memory."""
    ext = Path(filename or "").suffix.lower()
    if ext == ".docx":
        if docx is None:
            raise HTTPException(status_code=500, detail="python-docx is not installed.")
        d = docx.Document(io.BytesIO(content))
        parts: List[str] = []
        for p in d.paragraphs:
            if p.text.strip():
                parts.append(p.text.strip())
        for tbl in d.tables:
            for row in tbl.rows:
                row_txt = " ".join(c.text.strip() for c in row.cells if c.text.strip())
                if row_txt:
                    parts.append(row_txt)
        return "\n".join(parts)
    if ext in (".txt", ".md", ".csv", ""):
        return content.decode("utf-8", errors="replace")
    raise HTTPException(status_code=400, detail=f"Unsupported file type '{ext}'. Use .txt, .docx, or .md.")


def _clean_formatting(text: str) -> str:
    """Strip layout/formatting noise so comparison focuses purely on clinical content."""
    s = text or ""
    # Normalize Unicode quotes, dashes, and invisible/non-breaking spaces
    s = s.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    s = s.replace("–", "-").replace("—", "-").replace("−", "-")
    # Strip markdown headings, table pipes, bullets, and horizontal rules
    cleaned_lines: List[str] = []
    for raw_ln in s.splitlines():
        ln = raw_ln.strip()
        if not ln or re.fullmatch(r"[\-=_*~|:\s]+", ln):
            continue
        ln = re.sub(r"^#{1,6}\s+", "", ln)
        ln = re.sub(r"^(?:[•●▪◦▸►\*\-]+|\d{1,2}[.)]|[a-zA-Z][.)])\s+", "", ln)
        ln = ln.replace("|", " ")
        ln = ln.replace("**", "").replace("__", "").replace("`", "")
        ln = re.sub(r"\s+", " ", ln).strip()
        if ln:
            cleaned_lines.append(ln)
    return " ".join(cleaned_lines)


def _tokenize_words(text: str) -> List[str]:
    return re.findall(r"\S+", text or "")


def _norm_token(tok: str, *, ignore_case: bool, ignore_punct: bool) -> str:
    s = tok
    if ignore_punct:
        s = re.sub(r"^[^\w]+|[^\w]+$", "", s)
        s = re.sub(r"[^\w\-/'%+$:.]", "", s)
    if ignore_case:
        s = s.lower()
    return s


def _compute_cer(ref: str, hyp: str, *, ignore_case: bool, ignore_punct: bool) -> float:
    r = ref.strip()
    h = hyp.strip()
    if ignore_punct:
        r = re.sub(r"[^\w\s]", "", r)
        h = re.sub(r"[^\w\s]", "", h)
    if ignore_case:
        r = r.lower()
        h = h.lower()
    r = re.sub(r"\s+", " ", r)
    h = re.sub(r"\s+", " ", h)
    if not r:
        return 0.0 if not h else 100.0
    sm = difflib.SequenceMatcher(None, r, h, autojunk=False)
    # Character edit approximation using opcodes
    dist = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "replace":
            dist += max(i2 - i1, j2 - j1)
        elif tag == "delete":
            dist += i2 - i1
        elif tag == "insert":
            dist += j2 - j1
    return round(100.0 * dist / len(r), 2)


def compare_transcripts(
    ref_text: str,
    hyp_text: str,
    *,
    ignore_case: bool = True,
    ignore_punct: bool = True,
    ignore_formatting: bool = True,
) -> Dict[str, Any]:
    """Compute content-focused word alignment, order-independent content recall/F1, clinical metrics, and HTML diffs."""
    from collections import Counter

    ref_proc = _clean_formatting(ref_text) if ignore_formatting else (ref_text or "")
    hyp_proc = _clean_formatting(hyp_text) if ignore_formatting else (hyp_text or "")

    ref_raw = _tokenize_words(ref_proc)
    hyp_raw = _tokenize_words(hyp_proc)
    ref_norm = [_norm_token(t, ignore_case=ignore_case, ignore_punct=ignore_punct) for t in ref_raw]
    hyp_norm = [_norm_token(t, ignore_case=ignore_case, ignore_punct=ignore_punct) for t in hyp_raw]
    if ignore_formatting:
        # Drop any tokens that became empty after stripping pure formatting symbols
        ref_pairs = [(r, n) for r, n in zip(ref_raw, ref_norm) if n]
        hyp_pairs = [(h, n) for h, n in zip(hyp_raw, hyp_norm) if n]
        ref_raw = [p[0] for p in ref_pairs]
        ref_norm = [p[1] for p in ref_pairs]
        hyp_raw = [p[0] for p in hyp_pairs]
        hyp_norm = [p[1] for p in hyp_pairs]

    sm = difflib.SequenceMatcher(None, ref_norm, hyp_norm, autojunk=False)

    ref_html_parts: List[str] = []
    hyp_html_parts: List[str] = []
    uni_html_parts: List[str] = []
    errors: List[Dict[str, Any]] = []

    subs = 0
    dels = 0
    ins = 0
    hits = 0

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        r_chunk = " ".join(ref_raw[i1:i2])
        h_chunk = " ".join(hyp_raw[j1:j2])
        r_esc = html.escape(r_chunk)
        h_esc = html.escape(h_chunk)

        if tag == "equal":
            hits += i2 - i1
            ref_html_parts.append(r_esc)
            hyp_html_parts.append(h_esc)
            uni_html_parts.append(r_esc)
        elif tag == "replace":
            len_r = i2 - i1
            len_h = j2 - j1
            paired = min(len_r, len_h)
            subs += paired
            if len_r > len_h:
                dels += len_r - len_h
            elif len_h > len_r:
                ins += len_h - len_r
            ref_html_parts.append(f'<mark class="diff-sub">{r_esc}</mark>')
            hyp_html_parts.append(f'<mark class="diff-sub-new">{h_esc}</mark>')
            uni_html_parts.append(f'<mark class="diff-del">{r_esc}</mark> <mark class="diff-ins">{h_esc}</mark>')
            ctx_l = " ".join(ref_raw[max(0, i1 - 3):i1])
            ctx_r = " ".join(ref_raw[i2:min(len(ref_raw), i2 + 3)])
            errors.append({
                "op": "SUBSTITUTION",
                "pos": i1 + 1,
                "reference": r_chunk,
                "model": h_chunk,
                "context": f"...{ctx_l} [{r_chunk} -> {h_chunk}] {ctx_r}...".strip(),
            })
        elif tag == "delete":
            dels += i2 - i1
            ref_html_parts.append(f'<mark class="diff-del">{r_esc}</mark>')
            hyp_html_parts.append(f'<span class="diff-gap">[missing {i2 - i1}w]</span>')
            uni_html_parts.append(f'<mark class="diff-del">{r_esc}</mark>')
            ctx_l = " ".join(ref_raw[max(0, i1 - 3):i1])
            ctx_r = " ".join(ref_raw[i2:min(len(ref_raw), i2 + 3)])
            errors.append({
                "op": "DELETION",
                "pos": i1 + 1,
                "reference": r_chunk,
                "model": "",
                "context": f"...{ctx_l} [-{r_chunk}] {ctx_r}...".strip(),
            })
        elif tag == "insert":
            ins += j2 - j1
            ref_html_parts.append(f'<span class="diff-gap">[+{j2 - j1}w]</span>')
            hyp_html_parts.append(f'<mark class="diff-ins">{h_esc}</mark>')
            uni_html_parts.append(f'<mark class="diff-ins">{h_esc}</mark>')
            ctx_l = " ".join(hyp_raw[max(0, j1 - 3):j1])
            ctx_r = " ".join(hyp_raw[j2:min(len(hyp_raw), j2 + 3)])
            errors.append({
                "op": "INSERTION",
                "pos": i1 + 1,
                "reference": "",
                "model": h_chunk,
                "context": f"...{ctx_l} [+{h_chunk}] {ctx_r}...".strip(),
            })

    total_ref = len(ref_raw)
    wer_pct = round(100.0 * (subs + dels + ins) / total_ref, 2) if total_ref else (0.0 if not hyp_raw else 100.0)
    exact_match_pct = round(100.0 * hits / total_ref, 2) if total_ref else (100.0 if not hyp_raw else 0.0)
    cer_pct = _compute_cer(ref_proc, hyp_proc, ignore_case=ignore_case, ignore_punct=ignore_punct)

    # Order-independent Content Match (ignores section order & formatting completely)
    ref_cnt = Counter(ref_norm)
    hyp_cnt = Counter(hyp_norm)
    shared = sum((ref_cnt & hyp_cnt).values())
    ref_total_norm = sum(ref_cnt.values())
    hyp_total_norm = sum(hyp_cnt.values())
    content_recall_pct = round(100.0 * shared / ref_total_norm, 2) if ref_total_norm else (100.0 if not hyp_total_norm else 0.0)
    content_precision_pct = round(100.0 * shared / hyp_total_norm, 2) if hyp_total_norm else (100.0 if not ref_total_norm else 0.0)
    content_f1_pct = (
        round(2.0 * content_recall_pct * content_precision_pct / (content_recall_pct + content_precision_pct), 2)
        if (content_recall_pct + content_precision_pct) > 0
        else 0.0
    )
    missing_words = [{"word": w, "count": c} for w, c in (ref_cnt - hyp_cnt).most_common(100)]
    extra_words = [{"word": w, "count": c} for w, c in (hyp_cnt - ref_cnt).most_common(100)]

    # Clinical metrics: numbers & medical terms
    ref_nums = _extract_non_date_numbers(ref_proc)
    hyp_nums = _extract_non_date_numbers(hyp_proc)
    num_hit, num_tot = _multiset_recall(ref_nums, hyp_nums)
    num_acc_pct: Optional[float] = round(100.0 * num_hit / num_tot, 2) if num_tot else None

    ref_med = _extract_clinical_tokens(ref_proc, _CLINICAL_TERMS)
    hyp_med = _extract_clinical_tokens(hyp_proc, _CLINICAL_TERMS)
    med_hit, med_tot = _multiset_recall(ref_med, hyp_med)
    med_acc_pct: Optional[float] = round(100.0 * med_hit / med_tot, 2) if med_tot else None

    return {
        "metrics": {
            "ref_words": total_ref,
            "model_words": len(hyp_raw),
            "exact_hits": hits,
            "substitutions": subs,
            "deletions": dels,
            "insertions": ins,
            "wer_pct": wer_pct,
            "word_accuracy_pct": exact_match_pct,
            "cer_pct": cer_pct,
            "content_recall_pct": content_recall_pct,
            "content_precision_pct": content_precision_pct,
            "content_f1_pct": content_f1_pct,
            "numbers_acc_pct": num_acc_pct,
            "numbers_hits": num_hit,
            "numbers_total": num_tot,
            "medical_acc_pct": med_acc_pct,
            "medical_hits": med_hit,
            "medical_total": med_tot,
            "error_spans": len(errors),
        },
        "ref_html": " ".join(ref_html_parts),
        "hyp_html": " ".join(hyp_html_parts),
        "unified_html": " ".join(uni_html_parts),
        "errors": errors,
        "missing_words": missing_words,
        "extra_words": extra_words,
    }


_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ScribinAI — Word Compare &amp; Accuracy Verifier</title>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --panel-2: #0b1220; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --ok: #22c55e; --warn: #f59e0b; --err: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
  header { padding: 16px 24px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
  header h1 { margin: 0; font-size: 1.2rem; }
  .badge { font-size: 0.78rem; color: #052e16; background: #86efac; padding: 3px 10px; border-radius: 999px; font-weight: 600; }
  main { max-width: 1440px; margin: 0 auto; padding: 20px 24px 48px; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 900px) { .grid-2 { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
  .card label { font-weight: 600; font-size: 0.9rem; display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
  textarea { width: 100%; min-height: 170px; background: var(--panel-2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 10px; font-family: ui-monospace, Consolas, monospace; font-size: 0.88rem; line-height: 1.45; resize: vertical; }
  input[type=file] { font-size: 0.78rem; color: var(--muted); max-width: 240px; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 14px; margin: 16px 0; }
  button { background: var(--accent); color: #082f49; border: none; border-radius: 8px; padding: 9px 18px; font-weight: 700; cursor: pointer; font-size: 0.9rem; }
  button.secondary { background: #334155; color: var(--text); }
  button:hover { filter: brightness(1.08); }
  .chk { display: flex; align-items: center; gap: 6px; font-size: 0.88rem; color: var(--muted); cursor: pointer; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; margin: 16px 0; }
  .kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
  .kpi .lbl { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi .val { font-size: 1.35rem; font-weight: 700; margin-top: 4px; }
  .tabs { display: flex; gap: 8px; margin-bottom: 10px; }
  .tab { background: #1e293b; color: var(--muted); border: 1px solid var(--border); padding: 6px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.85rem; }
  .tab.active { background: var(--accent); color: #082f49; border-color: var(--accent); }
  .diff-box { background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px; padding: 14px; line-height: 1.75; font-size: 0.94rem; white-space: pre-wrap; word-break: break-word; min-height: 120px; }
  mark.diff-del { background: rgba(239, 68, 68, 0.28); color: #fecaca; text-decoration: line-through; padding: 1px 4px; border-radius: 4px; }
  mark.diff-ins { background: rgba(34, 197, 94, 0.28); color: #bbf7d0; padding: 1px 4px; border-radius: 4px; }
  mark.diff-sub { background: rgba(245, 158, 11, 0.28); color: #fde68a; padding: 1px 4px; border-radius: 4px; }
  mark.diff-sub-new { background: rgba(56, 189, 248, 0.28); color: #bae6fd; padding: 1px 4px; border-radius: 4px; }
  span.diff-gap { color: var(--muted); font-size: 0.78rem; font-style: italic; background: #1e293b; padding: 1px 5px; border-radius: 4px; }
  .legend { font-size: 0.8rem; color: var(--muted); display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 10px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  th, td { border-bottom: 1px solid var(--border); padding: 8px 10px; text-align: left; vertical-align: top; }
  th { color: var(--muted); font-size: 0.78rem; text-transform: uppercase; position: sticky; top: 0; background: var(--panel); }
  .op-SUBSTITUTION { color: #fde68a; font-weight: 700; }
  .op-DELETION { color: #fca5a5; font-weight: 700; }
  .op-INSERTION { color: #86efac; font-weight: 700; }
  .hidden { display: none; }
</style>
</head>
<body>
<header>
  <h1>ScribinAI — Transcript Word Compare &amp; Accuracy Verifier</h1>
  <span class="badge">100% Local · No External APIs · Zero Storage</span>
</header>
<main>
  <div class="grid-2">
    <div class="card">
      <label>
        <span>Actual / Reference Transcript</span>
        <input type="file" id="refFile" accept=".txt,.docx,.md" />
      </label>
      <textarea id="refText" placeholder="Paste the raw actual transcript here or upload a .txt / .docx file..."></textarea>
    </div>
    <div class="card">
      <label>
        <span>Model Output Transcript</span>
        <input type="file" id="hypFile" accept=".txt,.docx,.md" />
      </label>
      <textarea id="hypText" placeholder="Paste your model's output transcript here or upload a .txt / .docx file..."></textarea>
    </div>
  </div>

  <div class="controls">
    <button id="compareBtn">Compare Transcripts</button>
    <button class="secondary" id="sampleBtn">Load Synthetic Example</button>
    <button class="secondary" id="clearBtn">Clear</button>
    <button class="secondary" id="exportCsvBtn" disabled>Export Error CSV</button>
    <label class="chk"><input type="checkbox" id="ignoreFormatting" checked /> Content-Only (Ignore Formatting)</label>
    <label class="chk"><input type="checkbox" id="ignoreCase" checked /> Ignore Case</label>
    <label class="chk"><input type="checkbox" id="ignorePunct" checked /> Ignore Punctuation</label>
  </div>

  <div id="results" class="hidden">
    <div class="kpis" id="kpiGrid"></div>

    <div class="legend">
      <span><mark class="diff-sub">Reference replaced</mark> → <mark class="diff-sub-new">Model replaced</mark></span>
      <span><mark class="diff-del">Deleted (missed by model)</mark></span>
      <span><mark class="diff-ins">Inserted (hallucinated/extra)</mark></span>
    </div>

    <div class="tabs">
      <button class="tab active" data-tab="content">Content-Only Missing / Extra</button>
      <button class="tab" data-tab="side">Side-by-Side Diff</button>
      <button class="tab" data-tab="unified">Unified Inline Diff</button>
      <button class="tab" data-tab="table">Error Table (<span id="errCount">0</span>)</button>
    </div>

    <div id="tab-content" class="grid-2">
      <div class="card">
        <label>Missing Content Words (in Actual, NOT in Model)</label>
        <div class="diff-box" id="missingWordsBox"></div>
      </div>
      <div class="card">
        <label>Extra Content Words (in Model, NOT in Actual)</label>
        <div class="diff-box" id="extraWordsBox"></div>
      </div>
    </div>

    <div id="tab-side" class="grid-2 hidden">
      <div class="card">
        <label>Actual / Reference</label>
        <div class="diff-box" id="refDiff"></div>
      </div>
      <div class="card">
        <label>Model Output</label>
        <div class="diff-box" id="hypDiff"></div>
      </div>
    </div>

    <div id="tab-unified" class="card hidden">
      <label>Unified Inline Word Diff</label>
      <div class="diff-box" id="uniDiff"></div>
    </div>

    <div id="tab-table" class="card hidden">
      <div style="display:flex; gap:10px; align-items:center; margin-bottom:10px; flex-wrap:wrap;">
        <select id="opFilter" style="background:#0b1220;color:#e2e8f0;border:1px solid #334155;padding:6px 10px;border-radius:6px;">
          <option value="ALL">All Errors</option>
          <option value="SUBSTITUTION">Substitutions</option>
          <option value="DELETION">Deletions (Missed)</option>
          <option value="INSERTION">Insertions (Extra)</option>
        </select>
        <input id="searchErr" type="text" placeholder="Filter word..." style="background:#0b1220;color:#e2e8f0;border:1px solid #334155;padding:6px 10px;border-radius:6px;" />
      </div>
      <div style="max-height:460px; overflow:auto;">
        <table>
          <thead><tr><th>#</th><th>Type</th><th>Reference</th><th>Model Output</th><th>Context</th></tr></thead>
          <tbody id="errBody"></tbody>
        </table>
      </div>
    </div>
  </div>
</main>
<script>
let lastData = null;

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

async function uploadToTextarea(fileInput, targetId) {
  const f = fileInput.files[0];
  if (!f) return;
  const fd = new FormData();
  fd.append('file', f);
  const res = await fetch('/api/extract-text', { method: 'POST', body: fd });
  if (!res.ok) {
    alert('Failed to read file: ' + (await res.text()));
    return;
  }
  const j = await res.json();
  document.getElementById(targetId).value = j.text;
}

document.getElementById('refFile').addEventListener('change', e => uploadToTextarea(e.target, 'refText'));
document.getElementById('hypFile').addEventListener('change', e => uploadToTextarea(e.target, 'hypText'));

document.getElementById('sampleBtn').addEventListener('click', () => {
  document.getElementById('refText').value =
    "Allergies: The patient has no known drug allergies. Medications: naproxen 500 mg p.r.n. and Robaxin 750 mg. Physical Exam: HEENT normocephalic and atraumatic. Reflexes: biceps 2+, brachioradialis 2+. Plan: lumbar epidural steroid injection at L4-L5.";
  document.getElementById('hypText').value =
    "Allergies: The patient has drug allergies. Medications: noproxen 500 mg and nabaxin 750 mg. Physical Exam: HNT normal. Reflexes: biceps 2+, brachialis 2+. Plan: epidural steroid injection at L4-L5.";
});

document.getElementById('clearBtn').addEventListener('click', () => {
  document.getElementById('refText').value = '';
  document.getElementById('hypText').value = '';
  document.getElementById('results').classList.add('hidden');
  document.getElementById('exportCsvBtn').disabled = true;
  lastData = null;
});

document.querySelectorAll('.tab').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const id = btn.dataset.tab;
    ['content', 'side', 'unified', 'table'].forEach(t => {
      document.getElementById('tab-' + t).classList.toggle('hidden', t !== id);
    });
  });
});

function renderErrors() {
  if (!lastData) return;
  const op = document.getElementById('opFilter').value;
  const q = document.getElementById('searchErr').value.trim().toLowerCase();
  const rows = lastData.errors.filter(e =>
    (op === 'ALL' || e.op === op) &&
    (!q || e.reference.toLowerCase().includes(q) || e.model.toLowerCase().includes(q))
  );
  document.getElementById('errBody').innerHTML = rows.map(e =>
    `<tr><td>${e.pos}</td><td class="op-${e.op}">${e.op}</td><td>${esc(e.reference)}</td><td>${esc(e.model)}</td><td>${esc(e.context)}</td></tr>`
  ).join('') || '<tr><td colspan="5" style="color:#94a3b8;">No matching differences.</td></tr>';
}

document.getElementById('opFilter').addEventListener('change', renderErrors);
document.getElementById('searchErr').addEventListener('input', renderErrors);

document.getElementById('compareBtn').addEventListener('click', async () => {
  const ref = document.getElementById('refText').value;
  const hyp = document.getElementById('hypText').value;
  const fd = new FormData();
  fd.append('ref_text', ref);
  fd.append('hyp_text', hyp);
  fd.append('ignore_formatting', document.getElementById('ignoreFormatting').checked ? 'true' : 'false');
  fd.append('ignore_case', document.getElementById('ignoreCase').checked ? 'true' : 'false');
  fd.append('ignore_punct', document.getElementById('ignorePunct').checked ? 'true' : 'false');

  const res = await fetch('/api/compare', { method: 'POST', body: fd });
  if (!res.ok) {
    alert('Comparison failed: ' + (await res.text()));
    return;
  }
  const data = await res.json();
  lastData = data;
  const m = data.metrics;
  const cards = [
    ['Content F1 (Order-Free)', m.content_f1_pct + '%', m.content_f1_pct >= 90 ? '#86efac' : (m.content_f1_pct >= 75 ? '#fde68a' : '#fca5a5')],
    ['Content Recall', m.content_recall_pct + '%', m.content_recall_pct >= 90 ? '#86efac' : (m.content_recall_pct >= 75 ? '#fde68a' : '#fca5a5')],
    ['Word Accuracy (Ordered)', m.word_accuracy_pct + '%', m.word_accuracy_pct >= 90 ? '#86efac' : (m.word_accuracy_pct >= 75 ? '#fde68a' : '#fca5a5')],
    ['WER (Lower=Better)', m.wer_pct + '%', m.wer_pct <= 10 ? '#86efac' : (m.wer_pct <= 25 ? '#fde68a' : '#fca5a5')],
    ['CER', m.cer_pct + '%', '#e2e8f0'],
    ['Medical Term Acc', m.medical_acc_pct === null ? 'n/a' : `${m.medical_acc_pct}% (${m.medical_hits}/${m.medical_total})`, '#38bdf8'],
    ['Numbers Acc', m.numbers_acc_pct === null ? 'n/a' : `${m.numbers_acc_pct}% (${m.numbers_hits}/${m.numbers_total})`, '#38bdf8'],
    ['Ref / Model Words', `${m.ref_words} / ${m.model_words}`, '#e2e8f0'],
  ];
  document.getElementById('kpiGrid').innerHTML = cards.map(([l, v, c]) =>
    `<div class="kpi"><div class="lbl">${esc(l)}</div><div class="val" style="color:${c}">${esc(v)}</div></div>`
  ).join('');

  document.getElementById('missingWordsBox').innerHTML = (data.missing_words || []).length
    ? data.missing_words.map(x => `<mark class="diff-del">${esc(x.word)}${x.count > 1 ? ' ×' + x.count : ''}</mark>`).join(' ')
    : '<span style="color:#86efac;">No missing words — 100% content recall!</span>';
  document.getElementById('extraWordsBox').innerHTML = (data.extra_words || []).length
    ? data.extra_words.map(x => `<mark class="diff-ins">${esc(x.word)}${x.count > 1 ? ' ×' + x.count : ''}</mark>`).join(' ')
    : '<span style="color:#86efac;">No extra/hallucinated words!</span>';

  document.getElementById('refDiff').innerHTML = data.ref_html || '<span style="color:#94a3b8;">(empty)</span>';
  document.getElementById('hypDiff').innerHTML = data.hyp_html || '<span style="color:#94a3b8;">(empty)</span>';
  document.getElementById('uniDiff').innerHTML = data.unified_html || '<span style="color:#94a3b8;">(empty)</span>';
  document.getElementById('errCount').textContent = m.error_spans;
  renderErrors();
  document.getElementById('results').classList.remove('hidden');
  document.getElementById('exportCsvBtn').disabled = false;
});

document.getElementById('exportCsvBtn').addEventListener('click', () => {
  if (!lastData) return;
  const header = ['word_pos', 'op', 'reference', 'model_output', 'context'];
  const q = v => '"' + String(v ?? '').replace(/"/g, '""') + '"';
  const lines = [header.join(',')].concat(
    lastData.errors.map(e => [e.pos, e.op, e.reference, e.model, e.context].map(q).join(','))
  );
  const blob = new Blob([lines.join('\\n')], { type: 'text/csv;charset=utf-8;' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'transcript_word_diff.csv';
  a.click();
});
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _INDEX_HTML


@app.post("/api/extract-text")
async def extract_text_endpoint(file: UploadFile = File(...)) -> Dict[str, str]:
    raw = await file.read()
    text = extract_text_from_upload(file.filename or "upload.txt", raw)
    return {"filename": file.filename or "", "text": text}


@app.post("/api/compare")
def compare_endpoint(
    ref_text: str = Form(""),
    hyp_text: str = Form(""),
    ignore_case: str = Form("true"),
    ignore_punct: str = Form("true"),
    ignore_formatting: str = Form("true"),
) -> Dict[str, Any]:
    ic = ignore_case.lower() in ("true", "1", "yes", "on")
    ip = ignore_punct.lower() in ("true", "1", "yes", "on")
    im = ignore_formatting.lower() in ("true", "1", "yes", "on")
    return compare_transcripts(ref_text, hyp_text, ignore_case=ic, ignore_punct=ip, ignore_formatting=im)


def main() -> None:
    ap = argparse.ArgumentParser(description="Local Word-by-Word Transcript Compare Web App.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8050)
    args = ap.parse_args()
    print(f"\nScribinAI Word Compare running locally at http://{args.host}:{args.port} (no external APIs)\n")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
