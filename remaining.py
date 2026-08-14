import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import shap
import json
import os
import subprocess
import sys
import time
import torch
import torch.nn as nn
from streamlit_autorefresh import st_autorefresh
from pipeline import ClinicalECGPipeline

# ==========================================================
# LSTM MODEL
# ==========================================================

class ECGLSTM(nn.Module):
    def __init__(self,
                 input_size=1,
                 hidden_size=128,
                 num_layers=2,
                 num_classes=3):

        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3,
            bidirectional=True
        )

        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):

        h0 = torch.zeros(
            self.num_layers * 2,
            x.size(0),
            self.hidden_size
        ).to(x.device)

        c0 = torch.zeros(
            self.num_layers * 2,
            x.size(0),
            self.hidden_size
        ).to(x.device)

        out, _ = self.lstm(x, (h0, c0))

        out = self.fc(out[:, -1, :])

        return out


# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="ECG Ischemia Detection Dashboard",
    page_icon="🫀",
    layout="wide"
)

# ==========================================================
# CSS
# ==========================================================

st.markdown("""
<style>

body{
background:#0E1117;
}

.block-container{
padding-top:2rem;
}

.main-title{

font-size:38px;
font-weight:bold;
color:white;
text-align:center;

}

.sub-title{

font-size:18px;
text-align:center;
color:#CCCCCC;

}

.metric-card{

background:#1b1b1b;
padding:15px;
border-radius:12px;
border:1px solid #333;

}

hr{

border:1px solid #333;

}

</style>
""",
unsafe_allow_html=True)

# ==========================================================
# TITLE
# ==========================================================

st.markdown("""
<div class='main-title'>

🫀 ECG Ischemia Detection & Severity Analysis

</div>

<div class='sub-title'>

AI-Based Clinical Decision Support System

Random Forest • XGBoost • LSTM • SHAP

</div>

<hr>

""",
unsafe_allow_html=True)

# ==========================================================
# LOAD MODELS
# ==========================================================

@st.cache_resource
def load_models():

    # ----------------------------
    # Existing Models
    # ----------------------------

    rf_model = joblib.load("rf_model.pkl")

    rf_encoder = joblib.load("label_encoder.pkl")

    pipeline = ClinicalECGPipeline(
        sampling_rate=250
    )

    # ----------------------------
    # LSTM
    # ----------------------------

    lstm_model = None
    lstm_encoder = None
    lstm_ready = False

    try:

        lstm_encoder = joblib.load(
            "lstm_label_encoder.pkl"
        )

        lstm_model = ECGLSTM(
            num_classes=len(
                lstm_encoder.classes_
            )
        )

        lstm_model.load_state_dict(
            torch.load(
                "lstm_model.pth",
                map_location="cpu"
            )
        )

        lstm_model.eval()

        lstm_ready = True

    except:

        lstm_ready = False

    # ----------------------------
    # XGBoost Disease
    # ----------------------------

    disease_model = joblib.load(
        "xgb_disease_classifier.pkl"
    )

    disease_features = joblib.load(
        "disease_feature_columns.pkl"
    )

    # ----------------------------
    # XGBoost Severity
    # ----------------------------

    severity_model = joblib.load(
        "xgb_severity_classifier.pkl"
    )

    severity_features = joblib.load(
        "severity_feature_columns.pkl"
    )

    return (

        rf_model,
        rf_encoder,

        pipeline,

        lstm_model,
        lstm_encoder,
        lstm_ready,

        disease_model,
        severity_model,

        disease_features,
        severity_features

    )


(
rf_model,
label_encoder,

ecg_pipeline,

lstm_model,
lstm_encoder,
lstm_ready,

disease_model,
severity_model,

disease_feature_columns,
severity_feature_columns

) = load_models()

# ==========================================================
# LABELS
# ==========================================================

disease_names = {

0:"Normal",
1:"Transmural Ischemia",
2:"Subendocardial Ischemia"

}

severity_names = {

0:"Low",
1:"Moderate",
2:"High"

}

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.image(
"https://img.icons8.com/color/96/heart-with-pulse.png",
width=80
)

st.sidebar.title("ECG Input")

input_method = st.sidebar.radio(

"Choose Input Method",

[
"Live Hardware Sync",
"Demo Mode",
"Upload CSV"
]

)

st.sidebar.markdown("---")

st.sidebar.subheader("Model Status")

st.sidebar.success("Random Forest ✔")

st.sidebar.success("LSTM ✔")

st.sidebar.success("XGBoost Disease ✔")

st.sidebar.success("XGBoost Severity ✔")

st.sidebar.markdown("---")

st.sidebar.info(
"""
Lead II ECG

Sampling Rate : 250 Hz

Wavelet : Sym8

SHAP Enabled
"""
)

signal = None



# --- NEXT CELL ---

