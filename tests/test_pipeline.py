"""
tests/test_pipeline.py
======================
System-wide verification script using pytest and FastAPI TestClient.
Tests the end-to-end multimodal prediction pipeline.
"""

import sys
import json
import base64
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.deployment.api import app
from config import SPLITS_DIR, PROCESSED_DIR

client = TestClient(app)

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def get_test_samples(n=5):
    test_csv = SPLITS_DIR / "test.csv"
    if not test_csv.exists():
        pytest.skip("test.csv not found. Run dataset build first.")
    
    df = pd.read_csv(test_csv)
    return df.head(n)

def get_feature_metadata():
    meta_path = PROCESSED_DIR / "feature_metadata.json"
    if not meta_path.exists():
        pytest.skip("feature_metadata.json not found.")
    return json.loads(meta_path.read_text())

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_api_health():
    """Verify API health endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_full_pipeline_inference():
    """Verify end-to-end inference for 5 test samples."""
    samples = get_test_samples(5)
    meta = get_feature_metadata()
    tab_cols = meta["tab_cols"]
    demo_cols = meta.get("demo_cols", meta.get("demographics_cols", []))
    
    results = []
    
    for idx, row in samples.iterrows():
        # 1. Prepare Image (use a dummy black image if path is missing or for testing speed)
        # For a real integration test, we'd use the actual image, but for pipeline check:
        dummy_img_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=" # 1x1 black png
        
        # 2. Prepare Payload
        payload = {
            "image_base64": f"data:image/png;base64,{dummy_img_b64}",
            "labs": {col: float(row[col]) for col in tab_cols},
            "demographics": {col: float(row[col]) for col in demo_cols}
        }
        
        # 3. Call API
        response = client.post("/predict", json=payload)
        
        # 4. Assertions
        assert response.status_code == 200, f"Failed for subject {row['subject_id']}: {response.text}"
        data = response.json()
        
        expected_keys = [
            "disease_prediction", 
            "disease_probabilities", 
            "organ_risks", 
            "severity_level"
        ]
        for key in expected_keys:
            assert key in data, f"Missing key {key} in response"
            
        results.append({
            "subject_id": int(row["subject_id"]),
            "ground_truth": row["disease_label"],
            "prediction": data["disease_prediction"],
            "confidence": data["disease_probabilities"][data["disease_prediction"]]
        })
        
    # Save results
    output_path = PROJECT_ROOT / "tests" / "test_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {len(results)} test results to {output_path}")

if __name__ == "__main__":
    # Run with: pytest tests/test_pipeline.py
    pytest.main([__file__])
