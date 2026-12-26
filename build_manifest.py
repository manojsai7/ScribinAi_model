"""
build_manifest.py: Pair audio files in <prefix>_raw_audio/ with .txt transcripts in <prefix>_raw_transcripts/
and write <prefix>_raw_transcripts.csv (supports .m4a, .wav, .mp3, .flac, .ogg).

Usage:
    python build_manifest.py
    python build_manifest.py --prefix Applebaum_nov_2026
"""
import argparse
import os
import pandas as pd

DEFAULT_PREFIX = "Applebaum_nov_2026"
AUDIO_EXTS = (".m4a", ".wav", ".mp3", ".flac", ".ogg", ".dss")


def load_speaker_map(path):
    if not path or not os.path.exists(path):
        return {}
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if not {"filename", "speaker_id"} <= set(df.columns):
        raise ValueError(f"{path} must contain columns: filename, speaker_id")
    return {
        row["filename"].strip(): row["speaker_id"].strip()
        for _, row in df.iterrows()
        if row["filename"].strip() and row["speaker_id"].strip()
    }


def main():
    parser = argparse.ArgumentParser(description="Build raw_transcripts.csv from <prefix>_raw_audio/ and <prefix>_raw_transcripts/.")
    parser.add_argument("--prefix", default=DEFAULT_PREFIX, help="Folder prefix (default: Applebaum_nov_2026)")
    parser.add_argument("--speakers", default="speakers.csv", help="Optional CSV mapping filename -> speaker_id")
    args = parser.parse_args()
    RAW_AUDIO_DIR = f"{args.prefix.rstrip('_')}_raw_audio"
    RAW_TEXT_DIR = f"{args.prefix.rstrip('_')}_raw_transcripts"
    OUTPUT_CSV = f"{args.prefix.rstrip('_')}_raw_transcripts.csv"

    if not os.path.isdir(RAW_AUDIO_DIR):
        raise FileNotFoundError(f"Missing '{RAW_AUDIO_DIR}/' directory.")
    if not os.path.isdir(RAW_TEXT_DIR):
        raise FileNotFoundError(f"Missing '{RAW_TEXT_DIR}/' directory.")

    speaker_map = load_speaker_map(args.speakers)
    audio_files = sorted(
        f for f in os.listdir(RAW_AUDIO_DIR)
        if os.path.isfile(os.path.join(RAW_AUDIO_DIR, f)) and f.lower().endswith(AUDIO_EXTS)
    )
    txt_files = {
        os.path.splitext(f)[0]: f
        for f in os.listdir(RAW_TEXT_DIR)
        if os.path.isfile(os.path.join(RAW_TEXT_DIR, f)) and f.lower().endswith(".txt")
    }

    rows = []
    missing_txt = []
    matched_stems = set()

    for audio_file in audio_files:
        stem = os.path.splitext(audio_file)[0]
        txt_file = txt_files.get(stem)
        if not txt_file:
            missing_txt.append(audio_file)
            continue

        matched_stems.add(stem)
        txt_path = os.path.join(RAW_TEXT_DIR, txt_file)
        with open(txt_path, "r", encoding="utf-8-sig") as fh:
            text = " ".join(line.strip() for line in fh if line.strip())

        row = {"filename": audio_file, "txt_file": f"{RAW_TEXT_DIR}/{txt_file}", "transcription": text}
        if speaker_map:
            row["speaker_id"] = speaker_map.get(audio_file, stem)
        rows.append(row)

    orphan_txt = sorted(txt_files[s] for s in set(txt_files) - matched_stems)
    if missing_txt:
        print(f"[warn] {len(missing_txt)} audio file(s) missing matching .txt: {missing_txt[:5]}")
    if orphan_txt:
        print(f"[warn] {len(orphan_txt)} .txt file(s) have no matching audio: {orphan_txt[:5]}")
    if not rows:
        raise RuntimeError("No audio + transcript pairs were matched.")

    cols = ["filename", "txt_file", "speaker_id", "transcription"] if speaker_map else ["filename", "txt_file", "transcription"]
    pd.DataFrame(rows, columns=cols).to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"Wrote {len(rows)} paired recording(s) to {OUTPUT_CSV}.")


if __name__ == "__main__":
    main()
