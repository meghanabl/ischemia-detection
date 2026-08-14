import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import json
import os
import subprocess
import sys
import time
import torch
import torch.nn as nn
from streamlit_autorefresh import st_autorefresh
from pipeline import ClinicalECGPipeline
import neurokit2 as nk

# Define LSTM Architecture
class ECGLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=128, num_layers=2, num_classes=3):
        super(ECGLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.3, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, num_classes)
        
    def forward(self, x):
        h0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

# Page config
st.set_page_config(page_title="CardioVision Dashboard", page_icon="🫀", layout="wide")

# Custom CSS for modern styling
st.markdown("""
<style>
    body { background:#0E1117; }
    .block-container { padding-top:2rem; }
    .main-title { font-size:38px; font-weight:bold; color:white; text-align:center; }
    .sub-title { font-size:18px; text-align:center; color:#CCCCCC; }
    .metric-card { background:#1b1b1b; padding:15px; border-radius:12px; border:1px solid #333; }
    hr { border:1px solid #333; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class='main-title'>🫀 ECG Ischemia Detection & Severity Analysis</div>
<div class='sub-title'>AI-Based Clinical Decision Support System<br>Random Forest • XGBoost • LSTM • SHAP</div>
<hr>
""", unsafe_allow_html=True)

# --- Load Models & Pipeline ---
@st.cache_resource
def load_models():
    # Base RF
    rf = joblib.load('rf_model.pkl')
    le = joblib.load('label_encoder.pkl')
    pipeline = ClinicalECGPipeline(sampling_rate=250)
    
    # LSTM
    lstm_model, lstm_le, lstm_ready = None, None, False
    try:
        lstm_le = joblib.load('lstm_label_encoder.pkl')
        lstm_model = ECGLSTM(num_classes=len(lstm_le.classes_))
        lstm_model.load_state_dict(torch.load('lstm_model.pth', map_location='cpu'))
        lstm_model.eval()
        lstm_ready = True
    except Exception as e:
        print(f"LSTM not ready: {e}")
        
    # XGBoost Disease
    xgb_disease, disease_cols, xgb_disease_ready = None, None, False
    try:
        xgb_disease = joblib.load('xgb_disease_classifier.pkl')
        disease_cols = joblib.load('disease_feature_columns.pkl')
        xgb_disease_ready = True
    except Exception as e:
        print(f"XGB Disease not ready: {e}")
        
    # XGBoost Severity
    xgb_sev, sev_cols, xgb_sev_ready = None, None, False
    try:
        xgb_sev = joblib.load('xgb_severity_classifier.pkl')
        sev_cols = joblib.load('severity_feature_columns.pkl')
        xgb_sev_ready = True
    except Exception as e:
        print(f"XGB Severity not ready: {e}")
        
    return rf, le, pipeline, lstm_model, lstm_le, lstm_ready, xgb_disease, disease_cols, xgb_disease_ready, xgb_sev, sev_cols, xgb_sev_ready

try:
    rf_model, label_encoder, ecg_pipeline, lstm_model, lstm_le, lstm_ready, xgb_disease, disease_cols, xgb_disease_ready, xgb_sev, sev_cols, xgb_sev_ready = load_models()
except Exception as e:
    st.error(f"Failed to load base models: {e}")
    st.stop()

disease_names = {0: "Normal", 1: "Transmural Ischemia", 2: "Subendocardial Ischemia"}
severity_names = {0: "Low", 1: "Moderate", 2: "High"}

# --- Sidebar ---
st.sidebar.image("https://img.icons8.com/color/96/heart-with-pulse.png", width=80)
st.sidebar.title("ECG Input")
input_method = st.sidebar.radio("Choose Input Method", ["Live Hardware Sync", "Demo Mode (Random Signal)", "Upload CSV"])

st.sidebar.markdown("---")
st.sidebar.subheader("Model Status")
st.sidebar.success("Random Forest ✔")
if lstm_ready: st.sidebar.success("LSTM ✔") 
else: st.sidebar.error("LSTM ❌")
if xgb_disease_ready: st.sidebar.success("XGBoost Disease ✔")
else: st.sidebar.error("XGBoost Disease ❌ (Missing .pkl)")
if xgb_sev_ready: st.sidebar.success("XGBoost Severity ✔")
else: st.sidebar.error("XGBoost Severity ❌ (Missing .pkl)")
st.sidebar.markdown("---")
st.sidebar.info("Lead II ECG\\n\\nSampling Rate : 250 Hz\\n\\nWavelet : Sym8\\n\\nSHAP Enabled")

signal = None

if input_method == "Live Hardware Sync":
    if 'serial_pid' in st.session_state or st.session_state.get('is_recording', False):
        st_autorefresh(interval=2000, key="live_sync_refresh")
    st.sidebar.success("🟢 Live Sync Active: Monitoring for Bluetooth/USB data...")
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Serial Acquisition Control**")
    com_port = st.sidebar.text_input("COM Port", "COM3")
    
    if 'serial_pid' in st.session_state:
        status_text = "📡 Connecting..."
        if os.path.exists("serial_status.txt"):
            try:
                with open("serial_status.txt", "r") as f:
                    status_text = f.read().strip()
            except Exception:
                pass
        if "Failed" in status_text or "Error" in status_text:
            st.sidebar.error(status_text)
            try:
                subprocess.run(['taskkill', '/F', '/T', '/PID', str(st.session_state['serial_pid'])], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except: pass
            del st.session_state['serial_pid']
        else:
            st.sidebar.success(status_text)
    else:
        st.sidebar.info("🔴 Serial Reader Stopped.")
    st.sidebar.markdown("---")
    
    if os.path.exists('latest_signal.json'):
        try:
            current_mtime = os.path.getmtime('latest_signal.json')
            with open('latest_signal.json', 'r') as f:
                sig_data = json.load(f)
            if st.session_state.get('is_recording', False):
                if current_mtime != st.session_state.get('last_mtime', 0):
                    if 'recorded_signal' not in st.session_state:
                        st.session_state['recorded_signal'] = []
                    st.session_state['recorded_signal'].extend(sig_data)
                    st.session_state['last_mtime'] = current_mtime
                signal = np.array(st.session_state['recorded_signal'], dtype=float)
            else:
                signal = np.array(sig_data, dtype=float)
            st.session_state['signal'] = signal
            if st.session_state.get('analysis_complete', False):
                st.session_state['analyzed_signal'] = np.array(st.session_state.get('recorded_signal', sig_data), dtype=float)
            else:
                st.session_state['analyzed_signal'] = signal
            st.sidebar.info("Data loaded from latest sync.")
        except Exception as e:
            st.sidebar.warning("Waiting for valid signal data...")
    else:
        st.sidebar.warning("No live data received yet. Start Serial Acquisition!")
        if 'signal' in st.session_state: del st.session_state['signal']
        if 'analyzed_signal' in st.session_state: del st.session_state['analyzed_signal']

elif input_method == "Demo Mode (Random Signal)":
    if st.sidebar.button("Generate Random ECG Signal"):
        try:
            df_raw = pd.read_csv('ecg_dataset_72k_balanced.csv', header=None)
            random_row = df_raw.sample(1).iloc[0]
            signal = random_row.iloc[:-1].values.astype(float)
            true_label_numeric = random_row.iloc[-1]
            label_map = {0.0: "Transmural", 1.0: "Subendocardial", 2.0: "Normal"}
            st.session_state['demo_true_label'] = label_map.get(float(true_label_numeric), "Unknown")
            st.session_state['signal'] = signal
            st.session_state['analyzed_signal'] = signal
            st.session_state['needs_analysis'] = True
            st.session_state['analysis_complete'] = True
        except Exception as e:
            st.sidebar.error(f"Failed to load dataset for demo: {e}")

elif input_method == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload Patient CSV Data", type=["csv"])
    if uploaded_file is not None:
        try:
            df_up = pd.read_csv(uploaded_file, header=None)
            if len(df_up) > 1:
                st.sidebar.info(f"Dataset detected: {len(df_up)} patients/beats.")
                col1, col2 = st.sidebar.columns(2)
                with col1: from_row = st.number_input("From Row", min_value=0, max_value=len(df_up)-1, value=0)
                with col2: to_row = st.number_input("To Row", min_value=from_row, max_value=len(df_up)-1, value=min(from_row + 4, len(df_up)-1))
                rows_data = df_up.iloc[from_row:to_row+1]
                if len(df_up.columns) == 188: signal = rows_data.iloc[:, :-1].values.flatten()
                else: signal = rows_data.values.flatten()
            else:
                signal = df_up.values.flatten()
            st.session_state['signal'] = signal
            st.session_state['analyzed_signal'] = signal
            st.session_state['needs_analysis'] = True
            st.session_state['analysis_complete'] = True
        except Exception as e:
            st.sidebar.error(f"Invalid CSV format: {e}")

# --- Main Dashboard ---
if input_method == "Live Hardware Sync":
    st.markdown("### 🫀 Live Hardware Acquisition & Instructions")
    timer_col1, timer_col2 = st.columns([1, 2])
    with timer_col1: duration_opt = st.selectbox("Recording Duration", ["10 seconds", "30 seconds", "1 minute", "Custom"])
    with timer_col2:
        if duration_opt == "10 seconds": duration_sec = 10
        elif duration_opt == "30 seconds": duration_sec = 30
        elif duration_opt == "1 minute": duration_sec = 60
        else: duration_sec = st.number_input("Custom Duration (seconds)", min_value=1, value=10)
            
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("▶️ Start", use_container_width=True, help="Connect hardware and display ECG"):
            if 'serial_pid' not in st.session_state:
                proc = subprocess.Popen([sys.executable, 'read_usb_serial.py', '--port', com_port])
                st.session_state['serial_pid'] = proc.pid
                st.success(f"Started connection on {com_port}!")
    with col2:
        is_rec = st.session_state.get('is_recording', False)
        if st.button("⏺️ Record", use_container_width=True, help="Start capturing the ECG", disabled=is_rec):
            st.session_state['is_recording'] = True
            st.session_state['recording_start_time'] = time.time()
            st.session_state['recording_duration'] = duration_sec
            st.session_state['recorded_signal'] = []
            st.session_state['last_mtime'] = 0
            st.session_state['analysis_complete'] = False
            st.session_state['needs_analysis'] = False
            st.success("Recording started...")
    with col3:
        if st.button("⏹️ Stop", use_container_width=True, help="Stop the recording"):
            if 'serial_pid' in st.session_state:
                try: subprocess.run(['taskkill', '/F', '/T', '/PID', str(st.session_state['serial_pid'])], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except Exception: pass
                del st.session_state['serial_pid']
            st.session_state['is_recording'] = False
            st.warning("Stopped recording and connection.")
            
    if st.session_state.get('is_recording', False):
        elapsed = time.time() - st.session_state.get('recording_start_time', time.time())
        duration = st.session_state.get('recording_duration', 10)
        remaining = max(0, duration - elapsed)
        st.markdown(f"**⏺️ Recording in Progress** - Elapsed: {elapsed:.1f}s / {duration}s | Remaining: {remaining:.1f}s")
        st.progress(min(elapsed / duration, 1.0))
        if elapsed >= duration:
            st.session_state['is_recording'] = False
            st.session_state['analysis_complete'] = True
            st.session_state['needs_analysis'] = True
            st.success("✅ Recording Complete! Analyzing data...")
            if 'recorded_signal' in st.session_state and len(st.session_state['recorded_signal']) > 0:
                pd.DataFrame(st.session_state['recorded_signal']).to_csv("recorded_ecg_data.csv", index=False, header=False)

    st.markdown("---")

if 'signal' in st.session_state:
    signal = np.array(st.session_state['signal']).copy()
    analyzed_signal = np.array(st.session_state.get('analyzed_signal', signal)).copy()
    
    if np.max(signal) > 10.0:
        sig_std = np.std(signal) if np.std(signal) != 0 else 1.0
        signal = ((signal - np.mean(signal)) / sig_std) * 0.39
    if np.max(analyzed_signal) > 10.0:
        ana_std = np.std(analyzed_signal) if np.std(analyzed_signal) != 0 else 1.0
        analyzed_signal = ((analyzed_signal - np.mean(analyzed_signal)) / ana_std) * 0.39
    
    st.markdown("---")
    
    if input_method == "Live Hardware Sync":
        st.subheader("Live ECG Monitor")
        try: live_clean_sig = ecg_pipeline.adaptive_denoise(signal)
        except Exception: live_clean_sig = signal
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(signal, label="Raw Noise", color='gray', alpha=0.3)
        ax.plot(live_clean_sig, label="Filtered ECG", color='#00ff00' if st.session_state.get('is_recording') else '#00ccff', linewidth=1.5)
        ax.set_title("Recording..." if st.session_state.get('is_recording') else "Live Feed (Filtered & Stabilized)")
        ax.set_facecolor('black')
        ax.set_xlabel("Samples")
        ax.set_ylabel("Amplitude")
        ax.legend()
        st.pyplot(fig)
        
    should_analyze = False
    if input_method != "Live Hardware Sync": should_analyze = True
    elif st.session_state.get('analysis_complete', False): should_analyze = True
        
    if should_analyze:
        if st.session_state.get('needs_analysis', True):
            with st.spinner("Processing Full ECG Signal & AI Diagnosis..."):
                clean_sig = ecg_pipeline.adaptive_denoise(analyzed_signal)
                def get_ai_beat(sig):
                    if len(sig) <= 300: return sig
                    try:
                        _, rpeaks = nk.ecg_peaks(sig, sampling_rate=250)
                        r_idx = rpeaks.get('ECG_R_Peaks', [])
                        if len(r_idx) > 0:
                            center_r = r_idx[len(r_idx)//2]
                            start = max(0, center_r - 100)
                            end = start + 300
                            if end > len(sig): end, start = len(sig), len(sig) - 300
                            return sig[start:end]
                    except: pass
                    return sig[:300]
                    
                ai_clean_sig = get_ai_beat(clean_sig)
                morphology = ecg_pipeline.extract_morphology(clean_sig)
                wavelets = ecg_pipeline.extract_wavelet_features(ai_clean_sig)
                
                features = {}
                features.update(morphology)
                features.update(wavelets)
                df_features = pd.DataFrame([features]).fillna(0)
                
                expected_cols = getattr(rf_model, 'feature_names_in_', df_features.columns)
                df_features_rf = df_features.reindex(columns=expected_cols, fill_value=0)
                
                # Engine 1: Random Forest
                rf_probs = rf_model.predict_proba(df_features_rf)[0]
                rf_pred = rf_model.predict(df_features_rf)
                rf_diagnosis = label_encoder.inverse_transform(rf_pred)[0]
                
                # Engine 2: Deep Learning LSTM
                lstm_diagnosis = None
                lstm_probs = None
                if lstm_ready:
                    try:
                        input_tensor = torch.FloatTensor(ai_clean_sig).unsqueeze(0).unsqueeze(-1)
                        with torch.no_grad():
                            lstm_out = lstm_model(input_tensor)
                            lstm_probs_raw = torch.nn.functional.softmax(lstm_out, dim=1).cpu().numpy()[0]
                        lstm_pred_idx = np.argmax(lstm_probs_raw)
                        lstm_val = lstm_le.inverse_transform([lstm_pred_idx])[0]
                        mapping = {0.0: "Transmural Ischemia", 1.0: "Subendocardial Ischemia", 2.0: "Normal"}
                        lstm_diagnosis = mapping.get(float(lstm_val), str(lstm_val))
                        lstm_probs = np.array([lstm_probs_raw[2], lstm_probs_raw[1], lstm_probs_raw[0]])
                    except Exception as e:
                        print("LSTM inference failed:", e)

                # Engine 3: XGBoost Disease Classifier
                xgb_disease_diag = None
                xgb_disease_conf = 0.0
                disease_shap_vals = None
                if xgb_disease_ready:
                    try:
                        df_disease = df_features.reindex(columns=disease_cols, fill_value=0)
                        xgb_disease_pred = xgb_disease.predict(df_disease)
                        xgb_disease_probs = xgb_disease.predict_proba(df_disease)[0]
                        xgb_disease_diag = disease_names.get(int(xgb_disease_pred[0]), "Unknown")
                        xgb_disease_conf = np.max(xgb_disease_probs) * 100
                        # Explain Disease
                        explainer = shap.TreeExplainer(xgb_disease)
                        d_shap = explainer.shap_values(df_disease)
                        disease_shap_vals = d_shap[int(xgb_disease_pred[0])] if isinstance(d_shap, list) else d_shap
                    except Exception as e:
                        print(f"Disease Model Inference Error: {e}")

                # Engine 4: XGBoost Severity Classifier
                xgb_sev_diag = None
                sev_shap_vals = None
                if xgb_sev_ready:
                    try:
                        df_sev = df_features.reindex(columns=sev_cols, fill_value=0)
                        xgb_sev_pred = xgb_sev.predict(df_sev)
                        xgb_sev_diag = severity_names.get(int(xgb_sev_pred[0]), "Unknown")
                        # Explain Severity
                        explainer = shap.TreeExplainer(xgb_sev)
                        s_shap = explainer.shap_values(df_sev)
                        sev_shap_vals = s_shap[int(xgb_sev_pred[0])] if isinstance(s_shap, list) else s_shap
                    except Exception as e:
                        print(f"Severity Model Inference Error: {e}")

                # Calculate combined fallback SHAP if XGBoost is missing
                rf_shap_vals = None
                if disease_shap_vals is None:
                    explainer_rf = shap.TreeExplainer(rf_model)
                    rf_shap = explainer_rf.shap_values(df_features_rf)
                    rf_shap_vals = rf_shap[int(rf_pred[0])] if isinstance(rf_shap, list) else rf_shap

                # Extract clean features dict for display
                def safe_fmt(val, dec, is_hr=False):
                    if pd.isna(val): return "N/A"
                    return round(val, dec)
                    
                display_features = {
                    "QRS Duration (s)": safe_fmt(morphology.get('QRS_duration', np.nan), 3),
                    "Heart Rate (bpm)": safe_fmt(morphology.get('heart_rate', np.nan), 1, True),
                    "ST Deviation": safe_fmt(morphology.get('ST_segment_deviation', np.nan), 3),
                    "T-Wave Amp": safe_fmt(morphology.get('T_wave_amplitude', np.nan), 3)
                }
                
                st.session_state['analysis_results'] = {
                    'clean_sig': clean_sig,
                    'rf_diagnosis': rf_diagnosis,
                    'lstm_diagnosis': lstm_diagnosis,
                    'xgb_disease_diag': xgb_disease_diag,
                    'xgb_disease_conf': xgb_disease_conf,
                    'xgb_sev_diag': xgb_sev_diag,
                    'display_features': display_features,
                    'disease_shap_vals': disease_shap_vals,
                    'df_disease': df_features.reindex(columns=disease_cols, fill_value=0) if disease_cols is not None else None,
                    'sev_shap_vals': sev_shap_vals,
                    'df_sev': df_features.reindex(columns=sev_cols, fill_value=0) if sev_cols is not None else None,
                    'rf_shap_vals': rf_shap_vals,
                    'df_features_rf': df_features_rf
                }
                st.session_state['needs_analysis'] = False

        res = st.session_state.get('analysis_results', {})
        if res:
            if 'demo_true_label' in st.session_state:
                st.info(f"🧪 **Demo Mode Ground Truth:** This sample is actually **{st.session_state['demo_true_label']}**")
                
            # Render Disease Banner
            combined_diag = res['xgb_disease_diag'] if res['xgb_disease_diag'] else res['rf_diagnosis']
            # Map simple "Transmural" to "Transmural Ischemia" for color checking
            check_diag = combined_diag.replace(" Ischemia", "")
            color = "green" if check_diag == "Normal" else "crimson" if check_diag == "Transmural" else "darkorange"
            conf = res['xgb_disease_conf'] if res['xgb_disease_diag'] else 0.0
            
            banner_html = f"""
            <div style="background-color:{color};padding:20px;border-radius:10px;color:white;text-align:center;box-shadow: 0 4px 6px rgba(0,0,0,0.3);">
                <h3 style="margin:0;opacity:0.9;">CardioVision Multi-Engine AI Consensus</h3>
                <h1 style="margin:10px 0 0 0;font-size:42px;">{combined_diag}</h1>"""
            
            if res['xgb_disease_diag']:
                banner_html += f"<p style='margin:5px 0 0 0;font-size:16px;opacity:0.9;'>XGBoost Confidence: {conf:.1f}%</p>"
                
            if res['xgb_sev_diag'] and check_diag != "Normal":
                banner_html += f"<h2 style='margin:10px 0 0 0;font-size:28px;background:rgba(0,0,0,0.2);display:inline-block;padding:5px 15px;border-radius:20px;'>Severity: {res['xgb_sev_diag']}</h2>"
                
            banner_html += f"""
                <div style="display:flex; justify-content:center; gap: 40px; margin-top:15px; background:rgba(0,0,0,0.1); border-radius:5px; padding:10px;">
                    <div><p style="margin:0;font-size:12px;opacity:0.7;">Engine 1 (XGBoost)</p><h4 style="margin:0;">{res['xgb_disease_diag'] if res['xgb_disease_diag'] else 'Offline'}</h4></div>
                    <div><p style="margin:0;font-size:12px;opacity:0.7;">Engine 2 (Random Forest)</p><h4 style="margin:0;">{res['rf_diagnosis']}</h4></div>
                    <div><p style="margin:0;font-size:12px;opacity:0.7;">Engine 3 (Deep LSTM)</p><h4 style="margin:0;">{res['lstm_diagnosis'] if res['lstm_diagnosis'] else 'Offline'}</h4></div>
                </div>
            </div>
            """
            st.markdown(banner_html + "<br>", unsafe_allow_html=True)
        
            # Visualizations & Features
            col1, col2 = st.columns([2, 1])
            with col1:
                st.subheader("Analyzed ECG Waveform")
                fig, ax = plt.subplots(figsize=(10, 4))
                ax.plot(analyzed_signal, label="Raw Signal", alpha=0.5, color='gray')
                ax.plot(res['clean_sig'], label="Denoised (sym8)", color='blue', linewidth=1.5)
                ax.set_title("Adaptive Wavelet Denoising")
                ax.legend()
                st.pyplot(fig)
                
            with col2:
                st.subheader("Clinical Features")
                st.dataframe(pd.DataFrame(list(res['display_features'].items()), columns=["Feature", "Value"]), use_container_width=True)
                
            # SHAP Explainability
            st.markdown("---")
            st.subheader("🤖 AI Explainability (SHAP)")
            
            shap_col1, shap_col2 = st.columns(2)
            with shap_col1:
                st.markdown("**Disease Classification Influencers**")
                try:
                    if res['disease_shap_vals'] is not None:
                        fig_d, ax_d = plt.subplots(figsize=(6, 4))
                        shap.summary_plot(res['disease_shap_vals'], res['df_disease'], plot_type="bar", show=False)
                        st.pyplot(fig_d)
                    elif res['rf_shap_vals'] is not None:
                        fig_rf, ax_rf = plt.subplots(figsize=(6, 4))
                        shap.summary_plot(res['rf_shap_vals'], res['df_features_rf'], plot_type="bar", show=False)
                        st.pyplot(fig_rf)
                        st.caption("Showing RF SHAP (XGBoost missing)")
                except Exception as e:
                    st.warning("Could not plot Disease SHAP.")
            
            with shap_col2:
                st.markdown("**Severity Classification Influencers**")
                try:
                    if res['sev_shap_vals'] is not None:
                        fig_s, ax_s = plt.subplots(figsize=(6, 4))
                        shap.summary_plot(res['sev_shap_vals'], res['df_sev'], plot_type="bar", show=False)
                        st.pyplot(fig_s)
                    else:
                        st.info("Severity SHAP not available. Please upload XGB Severity models.")
                except Exception as e:
                    st.warning("Could not plot Severity SHAP.")
else:
    st.info("👈 Please use the sidebar to generate or upload an ECG signal to begin.")
