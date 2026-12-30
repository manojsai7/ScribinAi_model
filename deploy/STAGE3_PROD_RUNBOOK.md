# Stage 3 Production Hardening & Scaling Runbook

All local `$0` code changes are on `beta` across all 3 repos. Provision paid AWS resources below **only** when the client approves staging/live clinic rollout.

## 1. Zero-Cost Immediate Security Actions (`$0`)
- [ ] **S3 root cleanup (`ap-southeast-1`):** delete `.env`, `node_modules/`, and `.DS_Store` from the root of `s3://scribeinai/` in AWS Console (rotate any secrets that were inside that `.env`).
- [ ] **AWS BAA:** confirm signed AWS Business Associate Addendum in **AWS Artifact**.
- [ ] **IAM & Billing:** enforce MFA on root + admin users; create AWS Budget alarms at `$20` and `$50`.
- [ ] **Backend `npm audit`:** `b:\scribeinai_back` currently reports `59` production vulnerabilities (`24 critical`, `20 high`). Schedule targeted dependency upgrades on `beta` and re-run regression tests before merging to `main`.

## 2. EC2 Persistence (`systemd` + Elastic IP)
Install `/home/ubuntu/ScribinAi_model/deploy/scribin-api.service`:
```bash
sudo cp /home/ubuntu/ScribinAi_model/deploy/scribin-api.service /etc/systemd/system/scribin-api.service
sudo systemctl daemon-reload
sudo systemctl enable --now scribin-api
sudo systemctl status scribin-api
```
- Attach an **Elastic IP** (`~$3.65/mo` when idle/unattached, `$0` extra while attached to a running instance beyond public IPv4 fee) so stop/start never changes the API host IP.
- Keep `SCRIBIN_REQUIRE_API_KEY=true`, `SCRIBIN_GENERAL_MODEL_ID=GENERAL_v2`, `SCRIBIN_PINNED_DOCTORS=GENERAL_v2`, `SCRIBIN_FALLBACK_TO_GENERAL=false`, `SCRIBIN_CT2_BATCH_SIZE=8`.

## 3. Durable Zero-PHI Billing (`UsageMeterBackend`)
`pipeline/usage_meter.py` supports per-model token splitting (**Sonnet 5.5 Smart Review** vs **Haiku 5.5 Structuring**) and pluggable durable backends:
- **Local dev (`$0`):** `SCRIBIN_USAGE_BACKEND=sqlite` (default, WAL mode + auto-migration).
- **AWS DynamoDB (recommended for EC2 auto-scaling):**
  - Partition key: `job_id` (String)
  - GSI: `tenant_slug-recorded_at-index` (`tenant_slug` PK, `recorded_at` SK)
  - Set `SCRIBIN_USAGE_BACKEND=dynamodb` and `SCRIBIN_USAGE_DYNAMODB_TABLE=<table_name>`.
- **RDS PostgreSQL:**
  - Set `SCRIBIN_USAGE_BACKEND=postgres` and `SCRIBIN_USAGE_POSTGRES_DSN=<dsn>`.

## 4. HTTPS Edge & Private Networking (Only When Going Live)
- **ALB + ACM TLS 1.2+:** terminate HTTPS at ALB (`api.yourdomain.com`), block public `:8000` in security group (allow only ALB SG → instance `:8000`).
- **Secrets Manager:** move `SCRIBIN_API_KEYS`, `SCRIBIN_WEBHOOK_SECRET`, and DB credentials out of `.env` files.
- **VPC PrivateLink:** add interface endpoints for Bedrock & Secrets Manager (+ free S3 gateway endpoint) before HIPAA pentesting.

## 5. Short Live GPU Verification Window (`~$1–$3` for 1–2 hrs)
1. Start EC2 GPU (`g6.xlarge` recommended for production at `~$0.805/hr`).
2. Run `python scripts/pentest_smoke_check.py` (verifies `401`/`403`/`404`/`429` and zero-PHI audit logs).
3. Run `python scripts/load_test_jobs.py` (simulates 20-doctor burst under `SCRIBIN_CT2_BATCH_SIZE=8`).
4. Verify `GET /doctor/ai-usage` and check `DOI` / `DOB` / `visit_date` inside an exported `.docx`.
5. Stop EC2 immediately after verification until pilot go-live.
