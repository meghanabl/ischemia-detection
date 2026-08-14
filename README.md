# ECG Morphology-Driven Silent Myocardial Ischemia Risk Assessment Using Machine Learning

## Overview

Silent myocardial ischemia can occur without noticeable symptoms, making early identification difficult. This project presents an ECG-based machine learning system for analyzing ECG morphology and assessing the risk of myocardial ischemia.

The system combines ECG signal processing, wavelet-based denoising, feature extraction, machine learning, deep learning, and an interactive CardioVision ML Clinical Dashboard for ECG visualization, prediction, and explainability.

## Objectives

* To preprocess and denoise ECG signals and extract relevant morphological and wavelet-based features.
* To develop machine learning and deep learning models for ECG classification and myocardial ischemia risk assessment.
* To develop an interactive dashboard for ECG visualization, prediction, explainability, and real-time ECG analysis.

## System Workflow

ECG Signal
↓
Data Acquisition
↓
Preprocessing
↓
Butterworth Filtering
↓
Wavelet Denoising
↓
60-Second Segmentation
↓
Feature Extraction
↓
Machine Learning / Deep Learning
↓
ECG Classification
↓
Risk Assessment
↓
CardioVision Dashboard

## Dataset

The project uses ECG recordings from the PhysioNet Long-Term ST (LTST) Database.

The ECG recordings are processed using a sliding-window approach:

* Window size: 60 seconds
* Overlap: 50%

An augmented dataset containing approximately 72,000 ECG samples was used during model development.

The original large ECG datasets are not included in this repository because they exceed GitHub's individual file-size limit.

## ECG Signal Processing

### Butterworth Filtering

A Butterworth bandpass filter is used to reduce unwanted frequency components while preserving important ECG information.

### Wavelet Denoising

Wavelet-based denoising is applied to reduce noise while preserving important ECG morphology.

The project uses the Symlet (sym8) wavelet for ECG denoising.

Important ECG components preserved during processing include:

* QRS complex
* ST segment
* T-wave

## ECG Segmentation

Long-duration ECG recordings are divided into smaller segments for feature extraction and model training.

The project uses:

* Window length: 60 seconds
* Overlap: 50%

This sliding-window approach allows different portions of long ECG recordings to be analyzed independently.

## Feature Extraction

After preprocessing and denoising, relevant ECG features are extracted.

### Morphological Features

The project analyzes:

* P-wave
* QRS complex
* ST segment
* T-wave
* ST deviation
* QRS duration
* T-wave amplitude

### Heart Rate and HRV

Heart Rate and Heart Rate Variability (HRV) features are also considered during ECG analysis.

### Wavelet Features

Wavelet decomposition is used to obtain time-frequency information from ECG signals.

Statistical characteristics such as mean, standard deviation, and energy are extracted from the wavelet coefficients.

## Machine Learning and Deep Learning

### Random Forest

Random Forest is used as an ensemble machine learning classifier and is integrated into the CardioVision dashboard.

Model file: rf_model.pkl

### XGBoost

XGBoost is explored for ECG classification and prediction.

Model file: xgb_model.json

### Bidirectional LSTM

A Bidirectional Long Short-Term Memory (BiLSTM) model is implemented using PyTorch to learn temporal relationships in ECG sequences.

Model file: lstm_model.pth

Related files include:

* train_lstm.py
* lstm_training_log.txt
* lstm_classification_report.csv
* lstm_confusion_matrix.csv
* lstm_confusion_matrix.png

## GAN-Based Data Augmentation

GAN-based data augmentation is explored to increase the available training data and address class imbalance.

The augmented dataset was used during model development and contains approximately 72,000 ECG samples.

## CardioVision ML Clinical Dashboard

The project includes an interactive Streamlit-based CardioVision ML Clinical Dashboard for ECG analysis and machine learning-based prediction.

### Dashboard Features

* ECG waveform visualization
* Raw ECG signal visualization
* Denoised ECG visualization
* ECG feature display
* Automated classification
* Risk assessment
* SHAP-based explainability
* CSV Upload
* Demo Mode
* Live Hardware Sync

Main application: dashboard.py

## ECG Classification

The system analyzes ECG morphology and provides classification results using the trained machine learning models.

The project considers ECG categories including:

* Normal
* Transmural
* Subendocardial

The classification output is presented through the CardioVision dashboard.

## Explainable AI

The project uses SHAP (SHapley Additive exPlanations) to provide insight into the features contributing to machine learning predictions.

SHAP helps make the model output more interpretable by showing the contribution of individual ECG features to a prediction.

## Hardware Implementation

The project also explores real-time ECG acquisition using:

* Arduino Nano
* SparkFun AD8232 ECG sensor
* ECG electrodes
* USB/Serial communication

### Hardware Workflow

ECG Electrodes
↓
AD8232 ECG Sensor
↓
Arduino Nano
↓
Serial / USB Communication
↓
ECG Signal Processing
↓
Feature Extraction
↓
Machine Learning Model
↓
CardioVision Dashboard

The ECG sensor captures the electrical activity of the heart, while the Arduino Nano reads and transmits the ECG signal for further processing.

## Technologies Used

### Programming and Data Processing

* Python
* NumPy
* Pandas
* Scikit-learn

### Signal Processing

* Butterworth Filtering
* Discrete Wavelet Transform (DWT)
* Symlet Wavelet (sym8)
* Daubechies Wavelets
* ECG Segmentation
* ECG Denoising
* Signal-to-Noise Ratio Analysis

### Machine Learning

* Random Forest
* XGBoost
* Support Vector Machine
* Bidirectional LSTM
* GAN-based Data Augmentation

### Deep Learning

* PyTorch

### Explainable AI

* SHAP

### Application Development

* Streamlit

### Hardware

* Arduino Nano
* SparkFun AD8232 ECG Sensor

### Development Tools

* VS Code
* Jupyter Notebook
* Google Colab
* Git
* GitHub

## Project Structure

The repository contains the main ECG processing, feature extraction, machine learning, deep learning, dashboard, model, and evaluation files required for the project.

Important files include:

* dashboard.py
* dashboard_code.py
* api.py
* denoise_ecg.py
* balance_data.py
* calculate_snr.py
* extract_features.py
* pipeline.py
* run_pipeline.py
* train_ml.py
* train_lstm.py
* train_gan.py
* save_model.py
* generate_risk_predictions.py
* generate_balanced_dataset.py
* rf_model.pkl
* lstm_model.pth
* xgb_model.json
* requirements.txt
* project_synopsis.md

## Installation

### Clone the Repository

git clone [https://github.com/meghanabl/ischemia-detection.git](https://github.com/meghanabl/ischemia-detection.git)

### Navigate to the Project Directory

cd ischemia-detection

### Create a Virtual Environment

python -m venv venv

### Activate the Virtual Environment

Windows:

venv\Scripts\activate

Linux/macOS:

source venv/bin/activate

### Install Dependencies

pip install -r requirements.txt

## Running the Dashboard

Run the Streamlit application:

streamlit run dashboard.py

The dashboard will normally be available at:

[http://localhost:8501](http://localhost:8501)

## Input Modes

The CardioVision dashboard supports three input modes:

### Demo Mode

Used to demonstrate the ECG analysis pipeline without requiring hardware.

### CSV Upload

ECG data can be uploaded through a CSV file for processing and analysis.

### Live Hardware Sync

The system can receive ECG signals from the Arduino Nano and AD8232-based hardware setup through serial communication.

## Results

The project provides an end-to-end ECG analysis pipeline from signal acquisition and preprocessing to machine learning-based classification and risk assessment.

The repository contains outputs for:

* ECG denoising
* Feature analysis
* Model training
* LSTM classification
* Confusion matrix generation
* Risk prediction
* ECG visualization

Important result files include:

* denoising_comparison.png
* denoising_validation.csv
* feature_heatmap.png
* lstm_classification_report.csv
* lstm_confusion_matrix.csv
* lstm_confusion_matrix.png
* risk_prediction.csv
* ultimate_risk_predictions_72k.csv

## Limitations

* ECG signal quality can affect feature extraction and classification.
* Noise and artifacts may influence model predictions.
* Processing long-duration ECG recordings requires considerable computational resources.
* ECG morphology varies between individuals.
* Selection of filtering and denoising parameters requires experimentation.
* Further optimization is required for highly noisy ECG signals.
* Larger and more diverse datasets would improve system robustness.
* Further clinical validation is required before real-world clinical deployment.

## Future Scope

* Improve real-time ECG monitoring and risk assessment.
* Explore advanced deep learning architectures.
* Improve ECG denoising and signal-quality assessment.
* Train models using larger and more diverse ECG datasets.
* Integrate the system with wearable healthcare devices.
* Develop a mobile-based ECG monitoring application.
* Develop cloud-based remote ECG monitoring.
* Introduce automatic alerts for abnormal ECG patterns.
* Extend the system to additional cardiovascular conditions.
* Perform further clinical validation using independent datasets.

## Disclaimer

This project is developed for academic and research purposes only.

The predictions generated by this system should not be considered a medical diagnosis and should not replace evaluation by a qualified healthcare professional.

Clinical deployment would require further validation, independent testing, regulatory evaluation, and assessment by medical professionals.

## Project

ECG Morphology-Driven Silent Myocardial Ischemia Risk Assessment Using Machine Learning

An academic mini project in Medical Electronics Engineering, combining biomedical signal processing, machine learning, deep learning, explainable AI, real-time ECG acquisition, and interactive visualization.
