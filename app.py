"""
app.py: Live FastAPI web server + Clinical ASR Workstation UI for local or cloud demos.

Run locally ($0):
    python app.py
    -> Open http://127.0.0.1:8000 (or http://<LAN_IP>:8000 for teammates on same Wi-Fi)
"""
from __future__ import annotations

import os
import socket
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from infer import TranscriberEngine, discover_doctors

STATIC_DIR = Path(__file__).parent / "static"
ALLOWED_EXTS = {".wav", ".m4a", ".mp3", ".ogg", ".flac", ".webm", ".mp4"}

app = FastAPI(title="ScribinAI Medical ASR Workstation", version="1.0.0")
engine = TranscriberEngine(models_root="models")


def _get_lan_ip() -> str:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        return ip
    except Exception:
        return "127.0.0.1"


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    import torch
    doctors = discover_doctors(engine.models_root)
    return {
        "status": "ok",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "cuda_available": bool(torch.cuda.is_available()),
        "doctors": doctors,
        "default_doctor": doctors[0]["doctor_id"] if doctors else "DC-22248",
    }


@app.post("/api/transcribe")
async def transcribe_endpoint(
    file: UploadFile = File(...),
    doctor_id: str = Form("DC-22248"),
    apply_postprocess: bool = Form(True),
    rewrite_commands: bool = Form(True),
    normalize_dates: bool = Form(True),
    initial_prompt: str = Form(""),
    allow_base_fallback: bool = Form(False),
):
    suffix = Path(file.filename or "recording.webm").suffix.lower() or ".webm"
    if suffix not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported audio format '{suffix}'. Allowed: {sorted(ALLOWED_EXTS)}")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            tmp_path = tmp.name

        result = engine.transcribe_file(
            tmp_path,
            doctor_id=doctor_id.strip() or "DC-22248",
            initial_prompt=initial_prompt,
            apply_postprocess=apply_postprocess,
            rewrite_commands=rewrite_commands,
            normalize_dates=normalize_dates,
            allow_base_fallback=allow_base_fallback,
        )
        result["filename"] = file.filename or f"mic_recording{suffix}"
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


if __name__ == "__main__":
    import uvicorn

    lan_ip = _get_lan_ip()
    print("\n" + "=" * 60)
    print("  ScribinAI Live Medical ASR Workstation")
    print("  Local UI : http://127.0.0.1:8000")
    print(f"  LAN Share: http://{lan_ip}:8000  (same Wi-Fi teammates)")
    print("=" * 60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
