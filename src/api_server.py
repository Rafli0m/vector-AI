"""FastAPI inference service for Laravel and Next.js integration."""
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).parent))
from predict import PlantDiseasePredictor

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
_predictor: Optional[PlantDiseasePredictor] = None


def _resolve_default_path(rel_path: str) -> Path:
    cwd_candidate = Path(rel_path)
    return cwd_candidate if cwd_candidate.exists() else (_PROJECT_ROOT / rel_path)


def get_predictor() -> PlantDiseasePredictor:
    global _predictor
    if _predictor is None:
        default_onnx = _resolve_default_path("checkpoints/plant_convnext_multihead.onnx")
        default_pt = _resolve_default_path("checkpoints/best_model.pt")
        env_path = os.getenv("MODEL_PATH")
        if env_path:
            model_path = Path(env_path)
        elif default_onnx.exists():
            model_path = default_onnx
        else:
            model_path = default_pt
        lm_env = os.getenv("LABEL_MAPS_PATH")
        lm_path = Path(lm_env) if lm_env else None
        _predictor = PlantDiseasePredictor(model_path, label_maps_path=lm_path)
    return _predictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_predictor()
    yield


app = FastAPI(
    title="Plant Crop, Pest & Disease Recognition API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    pred = get_predictor()
    return {
        "status": "ok",
        "model_path": str(pred.model_path),
        "runtime": "onnxruntime" if pred.is_onnx else "pytorch",
        "img_size": pred.img_size,
        "crops": pred.label_maps["crops"],
    }


@app.get("/classes")
def list_classes():
    pred = get_predictor()
    return pred.label_maps["idx_to_cond"]


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    top_k: int = Query(default=3, ge=1, le=10),
    validate_plant: bool = Query(default=True),
):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 20 MB size limit.")
    try:
        return get_predictor().predict_bytes(data, top_k=top_k, validate_plant=validate_plant)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")
