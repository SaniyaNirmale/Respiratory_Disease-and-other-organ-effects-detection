"""
src/deployment/api.py
======================
FastAPI REST endpoint for respiratory disease prediction.
Updated to match JSON schema and singleton model loading.
"""

import base64
import io
import sys
import logging
import json
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    DEVICE, DISEASE_LABELS, SEVERITY_LABELS, ORGAN_LABELS,
    MODEL_CHECKPOINT, PROCESSED_DIR
)
from src.data.cxr_loader import get_val_transforms

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

# ---------------------------------------------------------------------------
# App Initialization
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Multi-Organ Digital Human Twin (MODHT) API",
    description="Multimodal Respiratory Disease Prediction Service",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Global State & Model Loading (Singleton)
# ---------------------------------------------------------------------------

class ModelManager:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelManager, cls).__new__(cls)
            cls._instance._model = None
            cls._instance._metadata = None
            cls._instance._transform = get_val_transforms()
            cls._instance._load()
        return cls._instance
    
    def _load(self):
        from src.models.fusion_model import MultimodalFusionModel
        
        # Load metadata
        meta_path = PROCESSED_DIR / "feature_metadata.json"
        if meta_path.exists():
            self._metadata = json.loads(meta_path.read_text())
            logger.info(f"Loaded feature metadata: {len(self._metadata['tab_cols'])} labs, {len(self._metadata['demo_cols'])} demo.")
        else:
            logger.warning(f"No metadata found at {meta_path}. Using defaults.")
            self._metadata = {"tab_cols": ["dummy"] * 80, "demo_cols": ["dummy"] * 8}
            
        # Initialize model
        tab_dim = len(self._metadata["tab_cols"])
        demo_dim = len(self._metadata["demo_cols"])
        self._model = MultimodalFusionModel(tab_input_dim=tab_dim, demo_input_dim=demo_dim)
        
        # Load weights
        ckpt_path = Path(MODEL_CHECKPOINT)
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=DEVICE)
            # Handle both raw state_dict and Lightning-style checkpoints
            state_dict = ckpt.get("state_dict", ckpt)
            # Remove 'model.' prefix if present (common in Lightning)
            state_dict = {k.replace("model.", ""): v for k, v in state_dict.items()}
            self._model.load_state_dict(state_dict, strict=False)
            logger.info(f"Loaded weights from {ckpt_path}")
        else:
            logger.warning(f"No checkpoint found at {ckpt_path}. Running with random weights.")
            
        self._model.to(DEVICE).eval()
    
    @property
    def model(self): return self._model
    
    @property
    def transform(self): return self._transform
    
    @property
    def metadata(self): return self._metadata

# Initialize singleton
manager = ModelManager()

# ---------------------------------------------------------------------------
# API Schemas
# ---------------------------------------------------------------------------

class PredictionRequest(BaseModel):
    image_base64: str
    labs: Dict[str, float]
    demographics: Dict[str, float]

class PredictionResponse(BaseModel):
    disease_prediction: str
    disease_probabilities: Dict[str, float]
    organ_risks: Dict[str, float]
    severity_level: str

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {
        "status": "ok", 
        "device": str(DEVICE),
        "model_loaded": manager.model is not None,
        "features": {
            "labs": len(manager.metadata["tab_cols"]),
            "demographics": len(manager.metadata["demographics_cols"] if "demographics_cols" in manager.metadata else manager.metadata["demo_cols"])
        }
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    try:
        # 1. Decode Image
        header, encoded = request.image_base64.split(",", 1) if "," in request.image_base64 else (None, request.image_base64)
        image_bytes = base64.b64decode(encoded)
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_tensor = manager.transform(img).unsqueeze(0).to(DEVICE)
        
        # 2. Prepare Tabular Tensors
        tab_cols = manager.metadata["tab_cols"]
        demo_cols = manager.metadata.get("demo_cols", manager.metadata.get("demographics_cols", []))
        
        tab_vals = [request.labs.get(c, 0.0) for c in tab_cols]
        demo_vals = [request.demographics.get(c, 0.0) for c in demo_cols]
        
        tab_tensor = torch.tensor(tab_vals, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        demo_tensor = torch.tensor(demo_vals, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        
        # 3. Inference
        with torch.no_grad():
            out = manager.model(img_tensor, tab_tensor, demo_tensor)
            
        # 4. Parse Results
        # Disease
        dis_probs = torch.softmax(out["disease_logits"], dim=-1)[0].cpu().numpy()
        dis_idx = int(dis_probs.argmax())
        dis_pred = DISEASE_LABELS[dis_idx]
        dis_map = {lbl: float(p) for lbl, p in zip(DISEASE_LABELS, dis_probs)}
        
        # Severity
        sev_probs = torch.softmax(out["severity_logits"], dim=-1)[0].cpu().numpy()
        sev_idx = int(sev_probs.argmax())
        sev_pred = SEVERITY_LABELS[sev_idx]
        
        # Organ Risks
        organ_probs = torch.sigmoid(out["organ_logits"])[0].cpu().numpy()
        organ_map = {lbl: float(p) for lbl, p in zip(ORGAN_LABELS, organ_probs)}
        
        return PredictionResponse(
            disease_prediction=dis_pred,
            disease_probabilities=dis_map,
            organ_risks=organ_map,
            severity_level=sev_pred
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    from config import API_HOST, API_PORT
    uvicorn.run("src.deployment.api:app", host=API_HOST, port=API_PORT, reload=True)
