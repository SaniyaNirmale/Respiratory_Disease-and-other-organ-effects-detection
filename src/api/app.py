"""
src/api/app.py
==============
FastAPI backend for the Respiratory Digital Human Twin.
Provides endpoints for multimodal prediction and report generation.
"""

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import json
import os
import shutil
from pathlib import Path
from typing import Optional

# Add project root
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.pipeline import RespiratoryTwinInference
from config import OUTPUTS_DIR

app = FastAPI(title="Respiratory Digital Twin API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global Inference Engine
# Will be initialized on startup or first request
inference_engine = None

def get_engine():
    global inference_engine
    if inference_engine is None:
        model_path = OUTPUTS_DIR / "checkpoints" / "best_model.pth"
        scaler_path = OUTPUTS_DIR / "scaler.pkl"
        if not model_path.exists():
            raise RuntimeError("Model checkpoint not found. Train the model first.")
        inference_engine = RespiratoryTwinInference(model_path, scaler_path)
    return inference_engine

@app.get("/")
def read_root():
    return {"message": "Respiratory Digital Human Twin API is online."}

@app.post("/predict")
async def predict_twin(
    creatinine: float = Form(...),
    alt: float = Form(...),
    ast: float = Form(...),
    troponin: float = Form(...),
    hemoglobin: float = Form(...),
    wbc: float = Form(...),
    bnp: float = Form(...),
    age: int = Form(...),
    bmi: float = Form(...),
    gender: str = Form(...),
    image: Optional[UploadFile] = File(None)
):
    try:
        engine = get_engine()
        
        # Save temp image if provided
        img_path = None
        if image:
            temp_dir = Path("temp")
            temp_dir.mkdir(exist_ok=True)
            img_path = temp_dir / image.filename
            with img_path.open("wb") as buffer:
                shutil.copyfileobj(image.file, buffer)
        
        # Prepare inputs
        labs = {
            'creatinine': creatinine, 'alt': alt, 'ast': ast, 
            'troponin': troponin, 'hemoglobin': hemoglobin, 
            'wbc': wbc, 'bnp': bnp, 'age': float(age), 'bmi': bmi
        }
        demo = {'age': age, 'gender': gender, 'bmi': bmi}
        
        # Run inference
        report = engine.predict(img_path, labs, demo)
        
        # Prepare response
        resp_data = {
            "disease": report['prediction']['disease'],
            "confidence": report['prediction']['confidence'],
            "severity": report['prediction']['severity'],
            "organ_risks": report['prediction']['organ_risks'],
            "all_probabilities": report['prediction'].get('all_probabilities', {}) # Ensure this exists
        }
        
        # Handle visual explanation (convert CV2 BGR to base64)
        if 'visual_explanation' in report:
            import cv2
            import base64
            _, buffer = cv2.imencode('.png', report['visual_explanation'])
            img_str = base64.b64encode(buffer).decode('utf-8')
            resp_data['gradcam_base64'] = img_str
            
        return {
            "status": "success",
            "data": resp_data
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
