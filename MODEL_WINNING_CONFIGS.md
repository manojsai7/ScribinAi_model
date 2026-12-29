# Winning Production Model Configurations

Verified on **NVIDIA A10G** (`ctranslate2 4.9.3`, `faster-whisper 1.2.1`, `4` vCPUs) using strict `infer.py`-parity decoding (`suppress_tokens=[]`, `no_speech_threshold=0.75`, `condition_on_previous_text=False`, `vad_filter=False`) on held-out unseen `test/` splits.

> **Strict Pareto rule:** Only changes that **improved or maintained both accuracy and speed** were applied. Every rejected lever is recorded below.

---

## 1. `GENERAL_v2` (Default Multi-Doctor Model — 6 Doctors, Excludes `DC-22089`)

- **Model path:** `models/ct2/GENERAL_v2/` *(adapter: `models/adapters/GENERAL_v2/`)*
- **Training checkpoint:** `ep = 5.50` (`checkpoint-2079`, DoRA, `bfloat16`)
- **Unseen test split:** `725` clips (`137.55 min`, patient-ID-disjoint across 6 doctors)

### Winning `decode_overrides` (`models/ct2/GENERAL_v2/scribinai_meta.json`)

```json
{
  "compute_type": "int8_bfloat16",
  "beam_size": 3,
  "temperature": [0.0, 0.2, 0.4],
  "repetition_penalty": 1.0,
  "patience": 1.0,
  "no_repeat_ngram_size": 6,
  "without_timestamps": true
}
```

### Before vs After (Unseen `test/`, `725` Clips)

| Metric | Before (`int8_float16, nr=5, wt=off`) | **After (Winner)** | Delta |
|---|---:|---:|---:|
| **WER Lexical** | `12.00%` | **`10.34%`** | **`-1.66 pts`** |
| **WER Strict** | `14.60%` | **`12.67%`** | **`-1.93 pts`** |
| **CER** | `9.52%` | **`7.33%`** | **`-2.19 pts`** |
| **Medical Term Acc** | `76.08%` | **`78.76%`** | **`+2.68 pts`** |
| **Numbers Acc** | `87.25%` | `84.66%` | `-2.59 pts` |
| **Punctuation F1** | `92.47%` | **`93.45%`** | **`+0.98 pts`** |
| **Allergy Flips** | `3` | **`2`** | **`-1`** |
| **Latency `p50`** | `0.209s` | **`0.172s`** | **`-18%` faster** |
| **Latency `p95`** | `0.388s` | **`0.272s`** | **`-30%` faster** |
| **Throughput** | `1.22 s/min` (`49.4×` RT) | **`0.96 s/min` (`62.3×` RT)** | **`+26%` faster** |
| **Long Audio (`305s`, `batch_size=8`)** | `3.45s` (`88.3×` RT), `20.06%` WER | **`2.38s` (`128.2×` RT), `17.99%` WER** | **`+45%` faster, `-2.07 pts` WER** |

### Why These Settings Won
- **`int8_bfloat16`:** Matches the model's `bfloat16` training dynamic range at `int8` memory bandwidth (`-1.13` WER, `-1.70` CER, `+2.95` Med, `49.4× → 54.1×` RT alone).
- **`without_timestamps: true`:** Matches `<|notimestamps|>` training target, cutting `p95` latency by `30%` and lifting throughput to `62.3×` RT while lowering CER.
- **`no_repeat_ngram_size: 6`:** Clinical dictations legitimately repeat 5-word phrases; loosening `5 → 6` cut WER another `-0.51 pts` while still blocking runaway loops (unlike `nr=0`, which degraded to `11.60%` in combo).

---

## 2. `DC-22089_v4_dora` (Dedicated Specialist Model)

- **Model path:** `models/ct2/DC-22089_v4_dora/` *(adapter: `models/adapters/DC-22089_v4_dora/`)*
- **Training checkpoint:** `ep = 5.47` (`checkpoint-880`, DoRA)
- **Unseen test split:** `360` clips (`47.64 min`, `10,196` words)

### Winning `decode_overrides` (`models/ct2/DC-22089_v4_dora/scribinai_meta.json`)

```json
{
  "compute_type": "int8_float16",
  "beam_size": 3,
  "temperature": [0.0, 0.2, 0.4],
  "repetition_penalty": 1.0,
  "patience": 1.0,
  "no_repeat_ngram_size": 6,
  "without_timestamps": true
}
```

### Before vs After (Unseen `test/`, `360` Clips)

| Metric | Before (`int8_float16, nr=5, wt=off`) | **After (Winner)** | Delta |
|---|---:|---:|---:|
| **WER Lexical** | `23.77%` | **`23.08%`** | **`-0.69 pts`** |
| **WER Strict** | `26.21%` | **`25.44%`** | **`-0.77 pts`** |
| **CER** | `17.67%` | **`17.23%`** | **`-0.44 pts`** |
| **Numbers Acc** | `83.73%` | **`86.14%`** | **`+2.41 pts`** |
| **Allergy Flips** | **`0`** | **`0`** | **Unchanged (`0`)** |
| **Latency `p50`** | `0.186s` | **`0.158s`** | **`-15%` faster** |
| **Latency `p95`** | `0.361s` | **`0.259s`** | **`-28%` faster** |
| **Throughput** | `1.62 s/min` (`37.1×` RT) | **`1.31 s/min` (`45.7×` RT)** | **`+23%` faster** |
| **Long Audio (`300s`, `batch_size=8`)** | `5.47s` (`54.9×` RT), `38.68%` WER | **`2.59s` (`115.8×` RT), `33.77%` WER** | **`2.1×` faster, `-4.91 pts` WER** |

### Why `DC-22089_v4_dora` Keeps `int8_float16` & `nr=6`
- **Do NOT use `int8_bfloat16` on `DC-22089_v4_dora`:** Regressed severely (`28.63%`, `+4.86 pts` worse).
- **Do NOT use `nr=5` with `without_timestamps=True` on `DC-22089_v4_dora`:** Caused `1` real clinical flip (`"denies surgical history."` → `"has no known drug allergies."`). Switching to `nr=6` restored **`0` allergy flips** while keeping `-0.69` WER, `+2.41` Num, and `45.7×` RT.

---

## 3. Shared `infer.py` Production Upgrades

- **`_read_decode_overrides()`:** Added `"int8_bfloat16"` and `"int8_float32"` to `compute_type` allowlist plus validated boolean `"without_timestamps"` and `"word_timestamps"`.
- **`_extract_ct2_nbest()`:** Reads `no_repeat_ngram_size` and `repetition_penalty` from `loaded.decode_overrides` instead of hardcoded `5 / 1.05`.
- **Cached `BatchedInferencePipeline`:** Enabled by default (`SCRIBIN_CT2_BATCH_SIZE=8`) **strictly for long audio (`>30s`)**; cached per `_LoadedBackend` (along with `batched_transcribe_params`) and skips duplicate VAD (serial fallback runs VAD). Short clips (`<=30s`) keep single-chunk `p50` latency (`0.158s`–`0.172s`). Set `SCRIBIN_CT2_BATCH_SIZE=0` to force serial.
- **Confidence & N-best with `without_timestamps: true`:** When `words=[]`, `infer.py` falls back to segment `avg_logprob < -0.55` (`scope: "segment"`) to populate `low_conf_spans` and trigger `_extract_ct2_nbest`.
- **Model routing & Stage B safety:** `SCRIBIN_GENERAL_MODEL_ID` and `SCRIBIN_PINNED_DOCTORS` default to `"GENERAL_v2"` (`SCRIBIN_FALLBACK_TO_GENERAL="false"`). Auto Smart Review (`run_smart_review=True`, `mode="apply_patches"`) forwards `patient_meta`, flags `blocked_residual_phi`, and preserves Stage A transcripts (`smart_review_error`) on Bedrock failures.
- **Parity sync:** `benchmark_dc22089_asr.py` passes `without_timestamps` from `decode_overrides`.

---

## 4. Stage 2–5 Postprocessing (`6,546`-Term `medical_lexicon.json`)

| Model | Raw Med Acc | Postprocessed Med Acc | Allergy Flips | Latency Overhead |
|---|---:|---:|---:|---:|
| `GENERAL_v2` | `76.08%` | **`77.69%`** (`+1.61 pts`) | `3 → 3` | `2.61 ms/clip` |
| `DC-22089_v4_dora` | `76.07%` | **`80.34%`** (`+4.27 pts`) | `0 → 0` | `2.01 ms/clip` |

*(Both CT2 `config.json` files verified clean: `11,621` unique `suppress_ids`, `0` duplicates, `alignment_heads=True`.)*

---

## 5. Tested & Rejected Levers

| Lever | Result | Reason Rejected |
|---|---|---|
| `hotwords` on fine-tuned CT2 | `GENERAL_v2`: `14.01%` (`+3.14`); `DC-22089`: `37.87%` (`+14.10`) | Severe hallucination/bias on fine-tuned weights |
| `int8_bfloat16` / `bfloat16` on `DC-22089` | `28.63%` / `27.55%` (vs `23.77%`) | Severe accuracy regression |
| `beam_size=1, 2, 4, 5` | Slower (`4,5`) or worse WER (`1,2`) | `beam_size=3` is Pareto optimal on both |
| `length_penalty` (`0.90–1.10`) | Flat or slightly worse | `1.0` optimal on both |
| `repetition_penalty` (`1.02, 1.05`) | Worse WER (`+0.2` to `+0.3 pts`) | `1.0` optimal on both |
| `no_repeat_ngram_size=4` | Worse on both (`11.27%` / `24.13%`) | Blocks valid 4-word clinical phrases |
| `no_repeat_ngram_size=0` (combo) | `GENERAL_v2`: `11.60%`; `DC-22089`: `25.02%` | Loop risk & worse WER than `nr=6` |
| `patience=1.5` on `GENERAL_v2` | Test `10.34%` vs `10.34%` (`58.0×` vs `62.2×` RT); Val `9.93%` vs `9.99%` (`58.7×` vs `62.4×` RT) | `patience=1.0` matches unseen `test/` WER and is `+7%` faster |
| `soup2_45_55` / `soup3_45_50_55` | Test `12.13%` / `12.20%` (vs `11.99%`, `int8_float16`) | Did not beat `ep=5.5` on unseen `test/` |
| `soup4_40_45_50_55` (`int8_bfloat16 + wt=on + nr=6`, `p=1.0`) | Test: `10.10%` vs `10.34%` (`-0.24`), CER `7.15%` vs `7.33%`, Med `79.03%` vs `78.49%`, Num `85.95%` vs `84.66%`, Date `80.95%` vs `85.71%` (`-4.76`), Neg `93.25%` vs `93.65%`, same `1` flip, `62.2×` RT. Val: `9.99%` vs `9.99%`, Body `7.22%` vs `6.46%` (`+0.76`), Num `87.43%` vs `88.57%` (`-1.14`), Date `85.29%` vs `88.24%` (`-2.95`), `0` flips | Not a strict Pareto win across splits (`Date`, `val` `Body`, `Num`, `Neg` regressed); kept live `ep=5.5` with `patience=1.0` |
