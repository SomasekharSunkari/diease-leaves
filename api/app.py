# api/app.py
# FastAPI backend for Plant Disease Detection
# Serves prediction API + static UI files
# Run: uvicorn api.app:app --host 0.0.0.0 --port 8000

import sys
import json
import time
import io
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from src.predict import PlantPredictor, get_all_diseases

# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Plant Disease Detection API",
    description="AI-powered plant disease detection using MobileNetV3 + CBAM attention",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────────────────────
#  Global predictor (loaded once at startup)
# ─────────────────────────────────────────────────────────────────────────────

predictor: PlantPredictor | None = None
MODEL_DIR = Path("models")
UI_DIR    = Path("ui")


@app.on_event("startup")
async def load_model():
    global predictor
    onnx_path = MODEL_DIR / "model.onnx"
    log_path  = MODEL_DIR / "training_log.json"

    # Read the image size that was actually used during training
    img_size = 128  # default fallback
    if log_path.exists():
        with open(log_path) as f:
            log = json.load(f)
            img_size = log.get("img_size", 128)

    if onnx_path.exists():
        try:
            predictor = PlantPredictor(model_dir=str(MODEL_DIR), img_size=img_size)
            print(f"Model loaded successfully. img_size={img_size}")
        except Exception as e:
            print(f"WARNING: Could not load model: {e}")
            predictor = None
    else:
        print("WARNING: No trained model found. Train first: python src/train.py")
        print(f"  Expected: {onnx_path.resolve()}")


# ─────────────────────────────────────────────────────────────────────────────
#  Static UI
# ─────────────────────────────────────────────────────────────────────────────

if UI_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")


@app.get("/")
async def serve_index():
    return RedirectResponse("/static/index.html")


@app.get("/library")
async def serve_library():
    return RedirectResponse("/static/library.html")


@app.get("/analytics")
async def serve_analytics():
    return RedirectResponse("/static/analytics.html")


# ─────────────────────────────────────────────────────────────────────────────
#  API Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": predictor is not None,
        "model_dir": str(MODEL_DIR.resolve()),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> Dict[str, Any]:
    """
    Upload a leaf image and get disease prediction.

    Returns:
        class_name, common_name, confidence, severity,
        symptoms, treatment, prevention, top3
    """
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please run training first: python src/train.py"
        )

    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    # Read and decode image
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read image: {e}")

    # Run inference
    t0 = time.time()
    try:
        result = predictor.predict(image)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {e}")

    result["inference_ms"] = round((time.time() - t0) * 1000, 1)
    return JSONResponse(content=result)


@app.get("/classes")
async def get_classes():
    """Return all 10 disease classes with their metadata."""
    return JSONResponse(content=get_all_diseases())


@app.get("/metrics")
async def get_metrics():
    """
    Return training log and evaluation report for the analytics dashboard.
    Returns empty structure if model hasn't been trained yet.
    """
    result: Dict[str, Any] = {
        "trained": False,
        "training_log": None,
        "eval_report": None,
    }

    log_path = MODEL_DIR / "training_log.json"
    eval_path = MODEL_DIR / "eval_report.json"

    if log_path.exists():
        with open(log_path) as f:
            result["training_log"] = json.load(f)
        result["trained"] = True

    if eval_path.exists():
        with open(eval_path) as f:
            result["eval_report"] = json.load(f)

    return JSONResponse(content=result)
