# ScribinAI Medical ASR Pipeline (`B:\scribinAi_model`)

Organized, secure, low-RAM Step 1 data preparation workspace for per-doctor medical dictations (`<doctor>_<month>_<year>` prefix convention).
Original source archives (`Applebaum/` and `nov_2026/`) remain completely untouched.

## Directory Structure (`Applebaum_nov_2026` — Doctor 1)

```text
B:\scribinAi_model\
├── Applebaum\                              # Source archive (read-only): DC-*.docx files
├── nov_2026\                               # Source archive (read-only): *.m4a files + documents/*.docx
├── Applebaum_nov_2026_paired_files\        # Objective 1+2 view: <file_id>.m4a, .docx, .txt adjacent by ID
├── Applebaum_nov_2026_raw_audio\           # Matched raw .m4a recordings (sorted chronologically by ID)
├── Applebaum_nov_2026_raw_docx\            # Matched .docx transcripts (exact matching IDs)
├── Applebaum_nov_2026_raw_transcripts\     # Objective 2: Verbatim UTF-8 .txt transcripts converted from .docx
├── Applebaum_nov_2026_split_audio\         # Objective 3: Whisper-compatible 16 kHz mono PCM_16 .wav clips (<= 28 s)
├── Applebaum_nov_2026_split_transcripts\   # Objective 3: Matching split .txt files (clean, no filler words)
├── Applebaum_nov_2026_raw_transcripts.csv  # Master index of paired recordings + durations + provenance
├── Applebaum_nov_2026_unmatched_report.csv # Audit log of unmatched files (not silently dropped)
├── Applebaum_nov_2026_manifest.csv         # Objective 3: 1-to-1 mapped CSV (audio_file, transcript_file, transcription, duration, source_file)
├── Applebaum_nov_2026_skipped.csv          # Audit log of dropped clips & reasons
├── organize_and_convert.py                 # Objective 1 & 2 script (exact ID pairing + python-docx -> verbatim .txt)
├── split_dataset.py                        # Objective 3 script (Silero VAD + faster-whisper anchor splitter)
├── verify_manifest.py                      # Gate check verifying split audio, split transcripts, and manifest CSV
├── build_manifest.py                       # Helper to rebuild <prefix>_raw_transcripts.csv
├── requirements.txt                        # Pinned Python dependencies
└── .venv\                                  # Isolated Python virtual environment
```

## Runbook

```powershell
cd B:\scribinAi_model
.\.venv\Scripts\Activate.ps1

# 1. Organize exact ID matches + convert .docx -> verbatim .txt
python organize_and_convert.py --prefix Applebaum_nov_2026

# 2. Split audio <= 28s & transcripts cleanly + build filler-free manifest CSV
python split_dataset.py --prefix Applebaum_nov_2026

# 3. Verify 1-to-1 mapping, 16 kHz mono WAV format, and clean text
python verify_manifest.py --prefix Applebaum_nov_2026
```
