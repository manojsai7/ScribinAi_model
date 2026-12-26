"""
organize_and_convert.py: Safely organize exact-ID matched audio + .docx pairs and
convert .docx transcripts to clean UTF-8 .txt files (preserving full verbatim text).

Source folders (kept 100% read-only / untouched):
    Applebaum/   -> DC-*.docx files
    nov_2026/    -> *.m4a audio files + documents/*.docx

Organized outputs created inside B:/scribinAi_model (default prefix: Applebaum_nov_2026):
    Applebaum_nov_2026_paired_files/      -> Matching <file_id>.m4a, .docx, .txt side-by-side
    Applebaum_nov_2026_raw_audio/         -> Exact matched audio files (<file_id>.m4a)
    Applebaum_nov_2026_raw_docx/          -> Exact matched .docx files (<file_id>.docx)
    Applebaum_nov_2026_raw_transcripts/   -> Verbatim converted UTF-8 transcripts (<file_id>.txt)
    Applebaum_nov_2026_raw_transcripts.csv -> Master paired manifest sorted chronologically by recording ID
    Applebaum_nov_2026_unmatched_report.csv -> Audit list of any unmatched .m4a or .docx files

Usage:
    python organize_and_convert.py
    python organize_and_convert.py --prefix Doctor02_dec_2026
"""
import argparse
import os
import re
import shutil
import av
import docx
import pandas as pd

APPLEBAUM_DIR = "Applebaum"
NOV_DIR = "nov_2026"
DEFAULT_PREFIX = "Applebaum_nov_2026"

AUDIO_EXTS = (".m4a", ".wav", ".mp3", ".flac", ".ogg", ".dss")
TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{6}Z)")


def sort_key(file_id):
    m = TS_RE.search(file_id)
    return (0, m.group(1), file_id) if m else (1, "", file_id)


def extract_docx_verbatim(docx_path):
    """Extract all non-empty paragraphs (and any table rows) verbatim using python-docx."""
    doc = docx.Document(docx_path)
    blocks = []
    for para in doc.paragraphs:
        raw = para.text.replace("\xa0", " ").replace("\r", "\n")
        for subline in raw.split("\n"):
            cleaned = " ".join(subline.split())
            if cleaned:
                blocks.append(cleaned)
    for tbl in doc.tables:
        for row in tbl.rows:
            cells = [" ".join(c.text.replace("\xa0", " ").split()) for c in row.cells]
            line = " | ".join(c for c in cells if c)
            if line:
                blocks.append(line)
    return "\n".join(blocks)


def get_audio_duration(path):
    with av.open(path) as container:
        return round(float(container.duration / av.time_base), 2)


def main():
    parser = argparse.ArgumentParser(description="Organize exact pairs and convert .docx -> .txt.")
    parser.add_argument("--prefix", default=DEFAULT_PREFIX, help="Folder prefix (default: Applebaum_nov_2026)")
    args = parser.parse_args()
    prefix = args.prefix.rstrip("_")
    PAIRED_DIR = f"{prefix}_paired_files"
    RAW_AUDIO_DIR = f"{prefix}_raw_audio"
    RAW_DOCX_DIR = f"{prefix}_raw_docx"
    RAW_TXT_DIR = f"{prefix}_raw_transcripts"
    MANIFEST_CSV = f"{prefix}_raw_transcripts.csv"
    UNMATCHED_CSV = f"{prefix}_unmatched_report.csv"

    if not os.path.isdir(APPLEBAUM_DIR) or not os.path.isdir(NOV_DIR):
        raise RuntimeError(f"Expected '{APPLEBAUM_DIR}/' and '{NOV_DIR}/' in {os.getcwd()}")

    # Index audio files in nov_2026
    m4a_files = {}
    for root, _, files in os.walk(NOV_DIR):
        for fname in sorted(files):
            if fname.lower().endswith(AUDIO_EXTS):
                stem = os.path.splitext(fname)[0]
                if stem in m4a_files:
                    raise RuntimeError(f"Duplicate audio stem detected: {stem}")
                m4a_files[stem] = os.path.join(root, fname)

    # Index .docx files in Applebaum and nov_2026/documents
    ab_docx = {}
    for root, _, files in os.walk(APPLEBAUM_DIR):
        for fname in sorted(files):
            if fname.lower().endswith(".docx"):
                stem = os.path.splitext(fname)[0]
                if stem in ab_docx:
                    raise RuntimeError(f"Duplicate Applebaum docx stem: {stem}")
                ab_docx[stem] = os.path.join(root, fname)

    nov_docx = {}
    nov_docs_dir = os.path.join(NOV_DIR, "documents")
    if os.path.isdir(nov_docs_dir):
        for fname in sorted(os.listdir(nov_docs_dir)):
            if fname.lower().endswith(".docx"):
                stem = os.path.splitext(fname)[0]
                nov_docx[stem] = os.path.join(nov_docs_dir, fname)

    # Match strictly by exact filename ID (allowing only verified trailing '_' normalization)
    matched = []
    used_ab_stems = set()
    used_nov_doc_stems = set()
    unmatched = []

    for audio_stem in sorted(m4a_files, key=sort_key):
        audio_path = m4a_files[audio_stem]
        docx_path = None
        match_rule = None

        if audio_stem in ab_docx:
            docx_path = ab_docx[audio_stem]
            used_ab_stems.add(audio_stem)
            match_rule = "exact_id_applebaum"
        elif audio_stem.rstrip("_") in ab_docx:
            alt_stem = audio_stem.rstrip("_")
            docx_path = ab_docx[alt_stem]
            used_ab_stems.add(alt_stem)
            match_rule = "normalized_trailing_underscore_applebaum"
        elif audio_stem in nov_docx:
            docx_path = nov_docx[audio_stem]
            used_nov_doc_stems.add(audio_stem)
            match_rule = "exact_id_nov_documents"

        if docx_path is None:
            unmatched.append({
                "kind": "audio",
                "file_id": audio_stem,
                "source_path": audio_path,
                "reason": "no_exact_filename_id_docx",
            })
            continue

        matched.append((audio_stem, audio_path, docx_path, match_rule))

    for stem, path in sorted(ab_docx.items()):
        if stem not in used_ab_stems:
            unmatched.append({
                "kind": "docx_applebaum",
                "file_id": stem,
                "source_path": path,
                "reason": "no_matching_audio_id_in_nov_2026",
            })

    # Prepare clean output folders (never touch Applebaum/ or nov_2026/)
    for d in (PAIRED_DIR, RAW_AUDIO_DIR, RAW_DOCX_DIR, RAW_TXT_DIR):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)

    rows = []
    for idx, (file_id, src_audio, src_docx, match_rule) in enumerate(matched, start=1):
        audio_ext = os.path.splitext(src_audio)[1].lower()
        audio_name = f"{file_id}{audio_ext}"
        docx_name = f"{file_id}.docx"
        txt_name = f"{file_id}.txt"

        txt_body = extract_docx_verbatim(src_docx)
        if not txt_body.strip():
            raise RuntimeError(f"Empty transcript after converting {src_docx}")

        dur_sec = get_audio_duration(src_audio)
        has_blanks = "___" in txt_body

        # Copy audio and docx safely into raw_audio/, raw_docx/, and paired_files/
        shutil.copy2(src_audio, os.path.join(RAW_AUDIO_DIR, audio_name))
        shutil.copy2(src_docx, os.path.join(RAW_DOCX_DIR, docx_name))
        shutil.copy2(src_audio, os.path.join(PAIRED_DIR, audio_name))
        shutil.copy2(src_docx, os.path.join(PAIRED_DIR, docx_name))

        # Write UTF-8 .txt into raw_transcripts/ and paired_files/
        for out_dir in (RAW_TXT_DIR, PAIRED_DIR):
            with open(os.path.join(out_dir, txt_name), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(txt_body + "\n")

        rows.append({
            "pair_index": idx,
            "file_id": file_id,
            "filename": audio_name,
            "docx_file": f"{RAW_DOCX_DIR}/{docx_name}",
            "txt_file": f"{RAW_TXT_DIR}/{txt_name}",
            "duration_sec": dur_sec,
            "has_blank_marker": has_blanks,
            "match_rule": match_rule,
            "transcription": " ".join(txt_body.splitlines()),
            "raw_text_multiline": txt_body,
            "source_audio_path": src_audio,
            "source_docx_path": src_docx,
        })

    # Verify strict 1-to-1 integrity
    audio_set = {os.path.splitext(f)[0] for f in os.listdir(RAW_AUDIO_DIR)}
    docx_set = {os.path.splitext(f)[0] for f in os.listdir(RAW_DOCX_DIR)}
    txt_set = {os.path.splitext(f)[0] for f in os.listdir(RAW_TXT_DIR)}
    assert audio_set == docx_set == txt_set, "Mismatch across raw_audio, raw_docx, raw_transcripts!"
    assert len(os.listdir(PAIRED_DIR)) == 3 * len(rows), "Mismatch in paired_files count!"

    df = pd.DataFrame(rows)
    # Save standard raw_transcripts.csv (compatible with split_dataset.py)
    df.drop(columns=["raw_text_multiline"]).to_csv(MANIFEST_CSV, index=False, encoding="utf-8")
    pd.DataFrame(unmatched).to_csv(UNMATCHED_CSV, index=False, encoding="utf-8")

    total_min = df["duration_sec"].sum() / 60.0
    print(f"Organized & converted {len(df)} exact pairs ({total_min:.2f} min / {total_min/60:.2f} hrs).")
    print(f"Blank markers ('___'): {int(df['has_blank_marker'].sum())} files.")
    print(f"Unmatched items logged to {UNMATCHED_CSV}: {len(unmatched)}")
    print(f"Folders verified 1-to-1: {PAIRED_DIR}/ ({len(os.listdir(PAIRED_DIR))} files), "
          f"{RAW_AUDIO_DIR}/ ({len(audio_set)}), {RAW_DOCX_DIR}/ ({len(docx_set)}), {RAW_TXT_DIR}/ ({len(txt_set)})")


if __name__ == "__main__":
    main()
