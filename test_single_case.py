"""
test_single_case.py
===================
Interactive script to test the Digital Twin on a single patient.
Generates a full report with Grad-CAM visualization.
"""

import os
import sys
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

# Add project root
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.pipeline import RespiratoryTwinInference
from config import SPLITS_DIR, OUTPUTS_DIR

def run_test(subject_id=None):
    # 1. Paths
    model_path = OUTPUTS_DIR / "checkpoints" / "best_model.pth"
    scaler_path = OUTPUTS_DIR / "scaler.pkl"
    test_csv = SPLITS_DIR / "test.csv"
    
    if not model_path.exists() or not scaler_path.exists():
        print("Error: Trained model or scaler not found. Please train the model first.")
        return

    # 2. Load Pipeline
    print("Initializing Respiratory Twin Inference Engine...")
    pipeline = RespiratoryTwinInference(model_path, scaler_path)
    
    # 3. Pick a Case
    df = pd.read_csv(test_csv)
    if subject_id:
        case = df[df['subject_id'] == subject_id]
        if case.empty:
            print(f"Subject ID {subject_id} not found in test set. Picking random.")
            case = df.sample(1)
    else:
        # Pick a random case that has an image
        case = df[df['has_cxr'] == 1].sample(1)
    
    row = case.iloc[0]
    subject_id = row['subject_id']
    print(f"\n--- Testing Patient: {subject_id} ---")
    
    # 4. Prepare Inputs
    lab_cols = ['creatinine', 'alt', 'ast', 'troponin', 'hemoglobin', 'wbc', 'bnp', 'age', 'bmi']
    labs = {col: row[col] for col in lab_cols}
    
    demo = {
        'age': row['age'],
        'gender': row['gender'],
        'bmi': row['bmi']
    }
    
    img_path = row['image_path']
    
    # 5. Predict
    report = pipeline.predict(img_path, labs, demo)
    
    # 6. Display Report
    pred = report['prediction']
    print("\n[ DIGITAL TWIN ASSESSMENT ]")
    print(f"Primary Disease: {pred['disease']} (Confidence: {pred['confidence']:.2%})")
    print(f"Severity Level:  {pred['severity']}")
    print("\n[ MULTI-ORGAN RISK STATUS ]")
    for organ, risk in pred['organ_risks'].items():
        status = "HIGH" if risk > 0.5 else "LOW"
        print(f" - {organ:<10}: {risk:.2%} ({status})")
        
    # 7. Show Visualization
    if 'visual_explanation' in report:
        vis = report['visual_explanation']
        # Convert BGR to RGB for matplotlib
        vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        
        plt.figure(figsize=(10, 8))
        plt.imshow(vis_rgb)
        plt.title(f"Digital Twin Lung Focus: {pred['disease']}\nPatient: {subject_id}")
        plt.axis('off')
        
        save_path = OUTPUTS_DIR / f"test_case_{subject_id}.png"
        plt.savefig(save_path)
        print(f"\nGrad-CAM explanation saved to: {save_path}")
        # plt.show() # Uncomment if in interactive env

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", type=str, help="Subject ID to test")
    args = parser.parse_args()
    
    run_test(args.id)
