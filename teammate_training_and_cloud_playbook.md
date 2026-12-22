# ScribinAI — Complete Teammate Training, S3 & Cloud Playbook

> Copy-paste guide for training a **new doctor model** or **multi-doctor `GENERAL` model** from scratch without overwriting existing models or pulling 1.5 GB checkpoints locally.

---

## 1. EC2 Instance Selection (Based on Demand)

| Use Case | Instance Type | GPU / VRAM | Recommended EBS | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Dataset rebuild + Training + CT2 + UI (Recommended)** | **`g5.xlarge`** | 1× A10G (24 GB) | **100 GB gp3** | Best speed/cost balance for `large-v3-turbo` and `large-v3` |
| **Light single-doctor training / Inference only** | `g4dn.xlarge` | 1× T4 (16 GB) | 80–100 GB gp3 | Use `--batch-size 4 --grad-accum 4` |
| **Large multi-doctor / full `large-v3` (`r=32`)** | `g5.2xlarge` | 1× A10G (24 GB, more CPU/RAM) | 120–150 GB gp3 | Faster audio preprocessing & dataloader |
| **UI + Bedrock testing only (no GPU ASR)** | `t3.medium` | CPU only | 30 GB gp3 | Very cheap, slow ASR |

**AWS Launch Settings:**
- **Region:** `us-east-1` (matches Bedrock & `s3://scribinai-dataset-us/`)
- **AMI:** **Deep Learning OSS Nvidia Driver AMI GPU PyTorch (Ubuntu)** (pre-installed CUDA + `/opt/pytorch/bin/python3`)
- **Key Pair (`.pem`):** Use your team key (e.g. `scribin-retrain.pem`) or create a personal key pair for your teammate.
- **IAM Role:** Attach an EC2 role with:
  - Read/write access to `s3://scribinai-dataset-us/*`
  - `bedrock:InvokeModel` (for Haiku/Nova structuring in `app.py`)
- **Security Group:** Allow inbound **SSH (port `22`) from My IP only**. Do **not** expose port `8000` publicly—always access `app.py` through an SSH tunnel.

### Windows `.pem` Permission Fix (Run Once per Teammate Laptop)
If SSH fails with `WARNING: UNPROTECTED PRIVATE KEY FILE!` / `Bad permissions`:
```powershell
icacls "C:\Users\<YOU>\Downloads\scribin-retrain.pem" /inheritance:r
icacls "C:\Users\<YOU>\Downloads\scribin-retrain.pem" /grant:r "$($env:USERNAME):(R)"
```

---

## 2. S3 Bucket Convention (`s3://scribinai-dataset-us/`)

Always use a **unique doctor ID** (e.g., `DC-99001`) and **versioned batch name** (e.g., `clean_v2`) so teammates never overwrite each other's files:

```text
s3://scribinai-dataset-us/
├── dataset/<DOCTOR_ID>/<BATCH>/
│   ├── train/       (audio WAVs + metadata.csv)
│   ├── validation/  (audio WAVs + metadata.csv)
│   └── test/        (audio WAVs + metadata.csv)
├── models/
│   ├── adapters/<MODEL_NAME>/
│   ├── merged/<MODEL_NAME>/
│   └── ct2/<MODEL_NAME>/
├── outputs/evaluations/<DOCTOR_ID>/<RUN_NAME>/
└── templates/       (shared .docx templates — sync from EC2 once)
```

---

## 3. Connect & Set Up the EC2 Environment

**From your laptop (PowerShell):**
```powershell
ssh -i "C:\path\to\scribin-retrain.pem" -L 8000:127.0.0.1:8000 ubuntu@<EC2_PUBLIC_IP>
```

**On EC2 (every new shell):**
```bash
export PATH="/opt/pytorch/bin:$PATH"
export LD_LIBRARY_PATH="/opt/pytorch/lib/python3.13/site-packages/nvidia/cublas/lib:${LD_LIBRARY_PATH:-}"
```

**First-time setup on a fresh EC2 instance:**
```bash
git clone https://github.com/manojsai7/ScribinAi_model.git
cd ~/ScribinAi_model
python3 -m pip install -q -r requirements_app.txt
# Verify GPU is active
python3 -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
# Optional: pull shared templates from S3 (once synced)
aws s3 sync s3://scribinai-dataset-us/templates/ ~/ScribinAi_model/templates/
```

---

## 4. Upload New Raw Dataset & Split Into `train` / `validation` / `test`

### A. Put Raw Audio + `.docx`/`.txt` Transcripts onto EC2
From your laptop (PowerShell):
```powershell
scp -i "C:\path\to\scribin-retrain.pem" -r "D:\path\to\NEW_DOCTOR_RAW" ubuntu@<EC2_PUBLIC_IP>:~/ScribinAi_model/raw_archive/NEW_DOCTOR_RAW
```
*(Or upload to a staging S3 prefix and pull onto EC2 with `aws s3 sync`.)*

### B. Run `rebuild_clean_dataset.py` (GPU Alignment + Train/Val/Test Split)
```bash
cd ~/ScribinAi_model

# 1. Quick 2-recording dry run first
python3 rebuild_clean_dataset.py \
  --doctor DC-99001 \
  --batch clean_v2 \
  --sources raw_archive/NEW_DOCTOR_RAW \
  --asr-model large-v3-turbo \
  --device cuda \
  --limit 2

# 2. Full rebuild & split
python3 rebuild_clean_dataset.py \
  --doctor DC-99001 \
  --batch clean_v2 \
  --sources raw_archive/NEW_DOCTOR_RAW \
  --asr-model large-v3-turbo \
  --device cuda
```

### C. Push the Clean Split Dataset to S3
```bash
aws s3 sync dataset/DC-99001/clean_v2/ s3://scribinai-dataset-us/dataset/DC-99001/clean_v2/
```

---

## 5. Train a Model (Single-Doctor or Multi-Doctor `GENERAL`)

Always run inside **`tmux`** so SSH disconnects don't kill training:
```bash
tmux new -s train
export PATH="/opt/pytorch/bin:$PATH"
export LD_LIBRARY_PATH="/opt/pytorch/lib/python3.13/site-packages/nvidia/cublas/lib:${LD_LIBRARY_PATH:-}"
cd ~/ScribinAi_model
```

### A. 1-Step Smoke Test (Always Run First)
```bash
python3 train_lora.py --doctor DC-99001 --batch clean_v2 --use-dora --dry-run
```

### B. Single-Doctor Training (DoRA + Merged Export, Versioned Paths)
```bash
python3 train_lora.py \
  --doctor DC-99001 \
  --batch clean_v2 \
  --model-id openai/whisper-large-v3-turbo \
  --use-dora \
  --epochs 4 \
  --batch-size 4 \
  --grad-accum 4 \
  --lr 1.5e-4 \
  --lora-r 16 \
  --lora-alpha 32 \
  --adapter-out-dir models/adapters/DC-99001_clean_v2_dora \
  --merged-out-dir models/merged/DC-99001_clean_v2_dora \
  --checkpoints-dir checkpoints/DC-99001_clean_v2_dora \
  --merge
```
*(Remove `--use-dora` for standard LoRA.)*

### C. Multi-Doctor Pooled `GENERAL` Model
```bash
# Pull existing doctors' clean_v2 datasets from S3 if on a fresh EC2:
aws s3 sync s3://scribinai-dataset-us/dataset/DC-22089/clean_v2/ dataset/DC-22089/clean_v2/
aws s3 sync s3://scribinai-dataset-us/dataset/DC-22380/clean_v2/ dataset/DC-22380/clean_v2/
aws s3 sync s3://scribinai-dataset-us/dataset/DC-22248/clean_v2/ dataset/DC-22248/clean_v2/

# Train in an isolated versioned directory (NEVER overwrite live GENERAL):
python3 train_lora.py \
  --doctor GENERAL \
  --doctors DC-22089 DC-22380 DC-22248 DC-99001 \
  --batches clean_v2 clean_v2 clean_v2 clean_v2 \
  --balance-doctors \
  --use-dora \
  --epochs 3 \
  --batch-size 8 \
  --grad-accum 2 \
  --adapter-out-dir models/adapters/GENERAL_v2_dora \
  --merged-out-dir models/merged/GENERAL_v2_dora \
  --checkpoints-dir checkpoints/GENERAL_v2_dora \
  --merge
```
*(Detach from `tmux` with `Ctrl+B` then `D`; re-attach anytime with `tmux attach -t train`.)*

---

## 6. Convert to CTranslate2 (`ct2`), Benchmark & Push to S3

### A. Convert Merged Model to Fast CT2 Format
```bash
ct2-transformers-converter \
  --model models/merged/DC-99001_clean_v2_dora \
  --output_dir models/ct2/DC-99001_clean_v2_dora \
  --copy_files tokenizer.json preprocessor_config.json \
  --quantization float16 \
  --force
```

### B. Read-Only Evaluation Benchmark
```bash
python3 benchmark_dc22089_asr.py \
  --manifest dataset/DC-99001/clean_v2/test/metadata.csv \
  --audio-root dataset/DC-99001/clean_v2 \
  --dc22089-ct2 models/ct2/DC-99001_clean_v2_dora \
  --skip-general \
  --skip-large-v3 \
  --out-dir outputs/benchmarks/DC-99001_clean_v2_dora
```

### C. Push Adapter, Merged Model, CT2 Model & Reports to S3
```bash
aws s3 sync models/adapters/DC-99001_clean_v2_dora/ s3://scribinai-dataset-us/models/adapters/DC-99001_clean_v2_dora/
aws s3 sync models/merged/DC-99001_clean_v2_dora/   s3://scribinai-dataset-us/models/merged/DC-99001_clean_v2_dora/
aws s3 sync models/ct2/DC-99001_clean_v2_dora/      s3://scribinai-dataset-us/models/ct2/DC-99001_clean_v2_dora/
aws s3 sync outputs/benchmarks/DC-99001_clean_v2_dora/ s3://scribinai-dataset-us/outputs/evaluations/DC-99001/clean_v2_dora/
```

---

## 7. Run Live UI on EC2 & Open on Localhost (`http://127.0.0.1:8000`)

**On EC2 (inside `tmux`):**
```bash
tmux new -s scribinai
export PATH="/opt/pytorch/bin:$PATH"
export LD_LIBRARY_PATH="/opt/pytorch/lib/python3.13/site-packages/nvidia/cublas/lib:${LD_LIBRARY_PATH:-}"
cd ~/ScribinAi_model
python3 app.py
```

**On your laptop (new PowerShell window):**
```powershell
ssh -i "C:\path\to\scribin-retrain.pem" -L 8000:127.0.0.1:8000 ubuntu@<EC2_PUBLIC_IP>
```
Then open **`http://127.0.0.1:8000`** in your browser. Verify GPU + loaded models:
```bash
curl -s http://127.0.0.1:8000/api/health | python3 -m json.tool
```

**When finished training/testing:** Stop the EC2 instance in AWS Console (or `aws ec2 stop-instances`) so you don't pay idle GPU charges!

---

## 8. Copy-Paste Prompt for Your Teammate to Give an LLM

```text
We are training a new US-English clinical Whisper ASR model in ScribinAi_model.
- Doctor ID: <DC-XXXXX>
- Batch name: clean_v2
- Raw dataset path (on EC2): raw_archive/<FOLDER_NAME>
- EC2 IP: <EC2_PUBLIC_IP>
- PEM key path: <LOCAL_PATH_TO_PEM>
- S3 bucket: s3://scribinai-dataset-us/

Rules:
1. NEVER overwrite existing models (models/ct2/GENERAL, models/adapters/GENERAL, etc.). Always use versioned output directories (<DOCTOR_ID>_<BATCH>_dora).
2. Always run a quick dry-run first (--limit 2 for rebuild_clean_dataset.py, --dry-run for train_lora.py).
3. Use /opt/pytorch/bin/python3 with CUDA on EC2 and run long jobs inside tmux.
4. Steps: verify CUDA -> rebuild & split dataset -> sync clean dataset to S3 -> dry-run train -> full DoRA train with --merge -> convert to CT2 float16 -> run read-only benchmark -> sync adapter/merged/ct2/eval reports to S3 -> start app.py and give me the SSH tunnel command for localhost:8000.
```

---

## 9. Core Context & Mandatory Safety Rules (For Configuring an LLM / Agent Workspace)

Paste this section as your workspace rules (e.g., `AGENTS.md` or the first message in a new chat) so every teammate's LLM/agent follows the exact same production and HIPAA rules.

### A. NEVER Push to GitHub (Hard Stop)
| Asset | Where It Belongs | Why |
| :--- | :--- | :--- |
| **Raw audio & split datasets** (`raw_archive/`, `dataset/`, `*.wav`, `*.m4a`, `metadata.csv`) | EC2 + `s3://scribinai-dataset-us/dataset/` | Contains **PHI** + huge binaries |
| **Patient docs & clinic templates** (`*.docx`, `*.doc`, surgical cost letters, generated notes) | Local / EC2 `templates/` + `s3://scribinai-dataset-us/templates/` | Contains PHI / private clinic files |
| **Secrets & credentials** (`.env`, `.env.*`, `*.pem`, AWS access keys, API keys) | Local secrets manager / EC2 `chmod 600 .env` | Security breach risk |
| **Model weights & checkpoints** (`models/adapters/`, `models/merged/`, `models/ct2/`, `checkpoints/`) | EC2 + `s3://scribinai-dataset-us/models/` | 1.5 GB+ binaries; keep Git lightweight |
| **Raw patient transcripts / eval CSVs / logs** (`outputs/evaluations/**/predictions_*.csv`, PHI logs) | EC2 + S3 (`outputs/`) | May contain patient names, DOBs, MRNs |

**Always run before `git commit` / `git push`:**
```bash
git status --short
git diff --cached --stat
```
Only commit **source code, tests, docs (zero PHI), and the audited `lexicon/medical_lexicon.json`**.

### B. HIPAA & Bedrock LLM Guardrails
- **De-identify locally first:** Always route transcripts through `pipeline/phi_vault.py` (18 HIPAA Safe Harbor identifiers) before sending text to AWS Bedrock.
- **No consumer LLM APIs:** Never send raw audio or unredacted PHI to non-BAA endpoints. Use AWS Bedrock in `us-east-1` with your signed AWS BAA (and `SCRIBIN_BEDROCK_ENDPOINT_URL` VPC endpoint + `SCRIBIN_AWS_BAA_CONFIRMED=true` in EC2 `.env` when enforced).
- **Minimum-necessary term repair:** `POST /api/repair-terms` only sends flagged spans—never the whole unredacted note.
- **No hallucination auto-replacements:** Never add one-off ASR garbage (e.g., `"rectal steroid"`, `"beating orcs"`) into `confusion_map` for silent rewriting. Flag dangerous errors as **`NEEDS_REVIEW`** instead.

### C. Model Training & Pipeline Core Rules
- **US-English only:** Keep `--language en` (never enable multilingual) and keep `pipeline/english_guard.py` non-ASCII token suppression active to prevent Chinese/Korean leakage.
- **Never overwrite live models:** Always write new runs to versioned directories (`models/{adapters,merged,ct2}/<DOCTOR_ID>_<BATCH>_dora`). Require held-out benchmark gates before promoting any model to replace `GENERAL`.
- **Keep `predictions` raw for headline metrics:** Evaluate using `eval_metrics.py` (raw mode first), and check **`allergy_negation_flip_count == 0`** alongside WER, Medical Term Acc, and Numbers Acc.
- **Always run EC2 Python from `/opt/pytorch/bin`:** Set `PATH="/opt/pytorch/bin:$PATH"` and `LD_LIBRARY_PATH` (system `python3` lacks `fastapi`/`torch` CUDA deps).
- **Do not pull 1.5 GB models to laptops:** Serve `app.py` on EC2 inside `tmux` and view at `http://127.0.0.1:8000` via SSH port forwarding.
- **Stop idle GPU instances:** Always run `aws ec2 stop-instances` or stop from the AWS Console as soon as training/testing ends.
- **Run tests locally before pushing code:** Use `.\.venv\Scripts\python.exe -m pytest -q` (currently **168 passed, 0 failed**).

### C2. Production CT2 Decoding Baseline (`8b2022e` vs `c3796ce`)
Measured on 40 held-out `DC-22089` test clips on EC2 (`models/ct2/GENERAL`, CUDA float16, `beam_size=5`):

| Commit | Config | `WER_lex` | `WER_strict` | `CER` | Foreign Scripts | 40-Clip Time | Role |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`8b2022e`** | `suppress_tokens=[]`, `temperature=0.0` (fine-tuned `ct2`) | 27.32% | 29.28% | 20.34% | 0 | **9.8s** | **Live fast CT2 baseline** |
| **`c3796ce`** | `suppress_tokens=EN (11,621)`, `temperature=default` | **26.64%** | **28.40%** | **19.59%** | 0 | 132.3s | **Accuracy ceiling** (13.5× slower in CT2) |

- `temperature=0.0` vs default had **0.00%** difference on these 40 clips.
- The 3-stage medical term repair commit (`91a29f3`) did **not** touch `infer.py` and stays active (`mode="suggest"` default, `O(1)` `stripped_terms`, Haiku 5.5 low-effort config, `Optional[str] = None` in `RepairTermsRequest`, negation guard, and out-of-lexicon block).
- The 5 restored lexicon terms from `c3796ce` (`acyclovir`, `dislocation`, `fasciitis`, `lansoprazole`, `trazodone`) and `auto_cutoff=88.0` / `flag_cutoff=76.0` remain active.

### D. Full Copy-Paste Workspace Bootstrap Prompt for Any Teammate
```text
You are working on ScribinAi_model (US-English clinical Whisper ASR + 7-stage safety pipeline + HIPAA PhiVault + AWS Bedrock .docx templating).

Hard rules:
1. NEVER commit or push PHI, raw audio (*.wav, *.m4a), split datasets (dataset/, metadata.csv), *.docx templates/notes, *.pem keys, .env files, model weights (models/, checkpoints/), or prediction CSVs to GitHub. Always run `git status --short` before committing.
2. Store datasets, models, checkpoints, templates, and eval outputs in S3 (`s3://scribinai-dataset-us/`), NEVER in Git.
3. Do NOT overwrite live models (`models/ct2/GENERAL`, `models/ct2/DC-22089_clean_v2`). Use versioned names (`<DOCTOR_ID>_<BATCH>_dora`).
4. Do NOT pull large model checkpoints locally—run training and `app.py` on EC2 (inside `tmux` using `/opt/pytorch/bin/python3` + CUDA) and access UI at `http://127.0.0.1:8000` via SSH tunnel (`-L 8000:127.0.0.1:8000`).
5. Keep US-English locked (`--language en`), keep `pipeline/phi_vault.py` scrubbing before any Bedrock call, never add hallucination phrases to `confusion_map` for silent auto-replacement, and surface clinical safety errors as `NEEDS_REVIEW`.
6. Before finishing any code change, run `.\.venv\Scripts\python.exe -m pytest -q` locally and confirm all tests pass.
```
