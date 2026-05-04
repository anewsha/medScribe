"""
MedScribe AI — FastAPI Backend Server

Serves the full pipeline: audio upload → ASR → Gemma 4 → structured notes.
Also serves the frontend UI.

Usage:
    python backend/app.py
    # or
    uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import json
import tempfile
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.models import (
    TranscribeTextRequest, ProcessingResult, HealthResponse
)

# ──────────────────────────────────────────────────────────────
# App Setup
# ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="MedScribe AI",
    description="Ambient Clinical Documentation Assistant powered by Gemma 4",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR / "static")), name="static")

# Global pipeline (lazy loaded)
_pipeline = None

def get_pipeline():
    global _pipeline
    if _pipeline is None:
        from inference.pipeline import MedScribePipeline
        adapter_path = os.environ.get("ADAPTER_PATH", "training/outputs/final_adapter")
        asr_model = os.environ.get("ASR_MODEL", "whisper-large")
        _pipeline = MedScribePipeline(
            adapter_path=adapter_path if Path(adapter_path).exists() else None,
            asr_model=asr_model,
        )
    return _pipeline


# ──────────────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the main frontend page."""
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return HTMLResponse(content=index_path.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>MedScribe AI</h1><p>Frontend not found.</p>")


@app.get("/health")
async def health_check():
    """Check server health and model status."""
    pipe = get_pipeline()
    return {
        "status": "healthy",
        "model_loaded": pipe.gemma._model is not None,
        "asr_loaded": pipe.asr._model is not None,
        "available_schemas": pipe.get_available_schemas(),
    }


@app.get("/schemas")
async def list_schemas():
    """List available hospital schemas."""
    pipe = get_pipeline()
    schemas = []
    for name, schema in pipe._schemas.items():
        schemas.append({
            "name": name,
            "display_name": schema.get("schema_name", name),
            "description": schema.get("description", ""),
            "fields": list(schema.get("fields", {}).keys()),
        })
    return {"schemas": schemas}


@app.get("/schemas/{schema_name}")
async def get_schema(schema_name: str):
    """Get a specific schema's full definition."""
    pipe = get_pipeline()
    schema = pipe._schemas.get(schema_name)
    if not schema:
        raise HTTPException(status_code=404, detail=f"Schema '{schema_name}' not found")
    return schema


@app.post("/process/audio")
async def process_audio(
    audio: UploadFile = File(...),
    language: str = Form(default="en"),
    schema_name: str = Form(default="soap"),
    patient_history: Optional[UploadFile] = File(default=None),
    patient_history_text: Optional[str] = Form(default=None),
):
    """
    Process an audio recording through the full pipeline.
    Audio → ASR → Gemma 4 → Structured Notes
    """
    pipe = get_pipeline()

    # Save uploaded audio to temp file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        content = await audio.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # Handle patient history upload
        history_path = None
        if patient_history:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as htmp:
                hcontent = await patient_history.read()
                htmp.write(hcontent)
                history_path = htmp.name

        # Run pipeline
        result = pipe.process_consultation(
            audio_path=tmp_path,
            language=language,
            schema=schema_name,
            patient_history_path=history_path,
            patient_history_text=patient_history_text,
        )

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)
        if history_path:
            os.unlink(history_path)


@app.post("/process/text")
async def process_text(request: TranscribeTextRequest):
    """
    Process a text transcript (skip ASR step).
    Useful for testing or when transcript is already available.
    """
    pipe = get_pipeline()

    try:
        result = pipe.process_text_transcript(
            transcript=request.transcript,
            schema=request.schema_name,
            patient_history_text=request.patient_history_text,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ocr/document")
async def ocr_document(document: UploadFile = File(...)):
    """Extract patient history from an uploaded document image."""
    pipe = get_pipeline()

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        content = await document.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        result = pipe.gemma.extract_patient_history(image_path=tmp_path)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)


# ──────────────────────────────────────────────────────────────
# Run
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    print(f"\n🩺 MedScribe AI starting on http://localhost:{port}")
    uvicorn.run("backend.app:app", host="0.0.0.0", port=port, reload=True)
