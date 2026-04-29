"""
src/deployment/streamlit_app.py
================================
Streamlit front-end for the Respiratory Disease Classification system.
Run with:  streamlit run src/deployment/streamlit_app.py
"""

import base64, io, json, sys, time
from pathlib import Path

import numpy as np
import requests
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import DISEASE_LABELS, SEVERITY_LABELS, ORGAN_LABELS, API_PORT

API_URL = f"http://localhost:{API_PORT}"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Respiratory AI Classifier",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* Dark theme tweaks */
.stProgress > div > div { background-color: #4A90D9; }
.metric-card { background: #1e2a3a; border-radius: 12px; padding: 16px; margin: 8px 0; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar – patient data
# ---------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/pulsar-gradient/96/lungs.png", width=80)
    st.title("Patient Data")
    st.divider()

    st.subheader("Demographics")
    gender     = st.selectbox("Gender", ["Male", "Female", "Other"])
    age        = st.slider("Age", 0, 120, 55)
    insurance  = st.selectbox("Insurance", ["Medicare", "Medicaid", "Private", "Self-Pay", "Other"])

    st.subheader("Vitals")
    heart_rate = st.number_input("Heart Rate (bpm)", 30, 200, 80)
    spo2       = st.number_input("SpO₂ (%)", 50, 100, 96)
    resp_rate  = st.number_input("Resp Rate (/min)", 5, 60, 16)
    temp_c     = st.number_input("Temperature (°C)", 32.0, 42.0, 37.0)

    st.subheader("Labs")
    ph     = st.number_input("Blood pH", 6.5, 8.0, 7.4, step=0.01)
    paco2  = st.number_input("PaCO₂ (mmHg)", 10, 100, 40)
    pao2   = st.number_input("PaO₂ (mmHg)", 20, 600, 95)
    wbc    = st.number_input("WBC (K/µL)", 0.0, 100.0, 7.5)
    creat  = st.number_input("Creatinine (mg/dL)", 0.0, 20.0, 1.0)

# Build feature vectors (dummy normalised)
demo_feats = [
    1 if gender == "Male" else 0,
    (age - 50) / 30,
    1 if insurance == "Medicare" else 0,
    1 if insurance == "Medicaid" else 0,
    0, 0, 0, 0,
]
tab_feats  = [
    (heart_rate - 70) / 20,
    (spo2 - 96) / 3,
    (resp_rate - 16) / 4,
    (temp_c - 37) / 1,
    (ph - 7.4) / 0.05,
    (paco2 - 40) / 10,
    (pao2 - 95) / 20,
    (wbc - 7.5) / 3,
    (creat - 1.0) / 0.5,
] + [0.0] * 71   # pad to 80

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
st.title("🫁 Respiratory Disease AI Classifier")
st.caption("Multimodal analysis using Chest X-Ray + MIMIC-IV clinical data")
st.divider()

col_img, col_result = st.columns([1, 1.5], gap="large")

with col_img:
    st.subheader("Upload Chest X-Ray")
    uploaded = st.file_uploader("JPEG / PNG / DICOM", type=["jpg", "jpeg", "png"])
    show_gradcam = st.toggle("Show Grad-CAM overlay", value=True)

    if uploaded:
        img = Image.open(uploaded)
        st.image(img, caption="Uploaded CXR", use_column_width=True)

with col_result:
    st.subheader("Prediction Results")

    if not uploaded:
        st.info("Upload a chest X-ray to get predictions.")
    else:
        with st.spinner("Analysing …"):
            try:
                resp = requests.post(
                    f"{API_URL}/predict",
                    files={"image": (uploaded.name, uploaded.getvalue(), "image/jpeg")},
                    data={
                        "tab_features":  json.dumps(tab_feats),
                        "demo_features": json.dumps(demo_feats),
                        "return_gradcam": str(show_gradcam).lower(),
                    },
                    timeout=60,
                )
                resp.raise_for_status()
                result = resp.json()

                # Disease
                disease = result["disease"]
                d_probs = result["disease_probs"]
                st.success(f"**Predicted Disease: {disease}**")
                for lbl, prob in sorted(d_probs.items(), key=lambda x: -x[1]):
                    st.progress(prob, text=f"{lbl}  {prob*100:.1f}%")

                st.divider()

                # Severity & organs
                c1, c2 = st.columns(2)
                with c1:
                    st.metric("Severity", result["severity"])
                    sev_probs = result["severity_probs"]
                    for lbl, p in sev_probs.items():
                        st.caption(f"{lbl}: {p*100:.1f}%")

                with c2:
                    st.markdown("**Organ Involvement**")
                    organ_flags = result["organ_flags"]
                    for organ, prob in organ_flags.items():
                        colour = "🔴" if prob > 0.5 else "🟢"
                        st.caption(f"{colour} {organ}: {prob*100:.0f}%")

                # Grad-CAM
                if show_gradcam and result.get("gradcam_heatmap"):
                    st.divider()
                    st.subheader("Grad-CAM Explanation")
                    heatmap_bytes = base64.b64decode(result["gradcam_heatmap"])
                    heatmap_img   = Image.open(io.BytesIO(heatmap_bytes))
                    st.image(heatmap_img, caption="Model attention regions", use_column_width=True)

            except requests.ConnectionError:
                st.error(f"Cannot connect to API at {API_URL}. Start the server first:\n`python -m uvicorn src.deployment.api:app --port {API_PORT}`")
            except Exception as e:
                st.error(f"Prediction failed: {e}")
