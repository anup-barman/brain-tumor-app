# Brain Tumor MRI Classification & Explainable Decision Support

[![Streamlit App](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://brain-tumor-detection-group08.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21%2B-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Course](https://img.shields.io/badge/CSE431-Machine%20Learning%20(Fall%202026)-1D4ED8)](#project-team)

An explainable deep learning web application for **Brain Tumor MRI Screening and Decision Support**, built with a fine-tuned **MobileNetV2** convolutional neural network, **Grad-CAM** visual attribution, and an automated, doctor-friendly **Clinical Screening Summary**.

> **Live Application:** [brain-tumor-detection-group08.streamlit.app](https://brain-tumor-detection-group08.streamlit.app/)

> **Medical Disclaimer:** This software is an academic machine learning prototype developed for educational decision-support research. It is **not** a certified medical device and must not be used as a substitute for clinical diagnosis by a qualified radiologist or physician.

---

## Key Features

- **Real-Time MRI Screening:** Upload a brain MRI scan (`JPG`, `JPEG`, `PNG`, `TIF`, `TIFF`) or test immediately with 5 built-in unseen sample scans (`Brain Tumor` and `Healthy`).
- **Visual Region Highlighting (Grad-CAM):** Displays an adjustable opacity overlay highlighting the anatomical region driving the model's prediction (`out_relu` convolutional feature map).
- **Doctor-Friendly Clinical Summary:** Presents findings in plain clinical language without machine learning jargon across four structured sections:
  1. **Screening Result** (*Suspicious Region Flagged — Possible Brain Tumor* or *No Suspicious Mass Detected — Appears Normal*) with confidence tier (*High*, *Moderate*, or *Low / Borderline*).
  2. **Where the System Looked** (anatomical quadrant and focus description).
  3. **Visual Observations** (tissue contrast/border characteristics and left–right hemispheric symmetry).
  4. **Suggested Next Step** (confidence-tailored clinical recommendation and medical disclaimer).
- **Collapsible Technical AI Details:** Expands on demand for technical reviewers to inspect Grad-CAM attention area %, hotspot vs. background intensity contrast, Canny edge density, hemispheric asymmetry score, exact class probabilities, and probability margin.
- **Downloadable Text Report:** One-click export of `mri_analysis_report.txt` containing the clinical summary and technical appendix.

---

## Machine Learning Pipeline & Model Performance

The model powering this app was developed and validated across three reproducible Kaggle notebooks using a deduplicated MRI dataset (`preetviradiya/brian-tumor-dataset`):

| Stage | Kaggle Notebook | Scope |
| :--- | :--- | :--- |
| **1. Data & Features** | [Brain Tumor Preprocess and Features](https://www.kaggle.com/code/anupbarman117/brain-tumor-preprocess-and-features) | MD5 deduplication (4,056 unique scans; 544 exact duplicates removed), stratified 70/15/15 split, 224×224 RGB preprocessing, 6 radiomic features + 1,280-dim MobileNetV2 embeddings, train-only `StandardScaler` + `PCA(n_components=0.95)` |
| **2. Model Comparison** | [Train 8 Models on Brain Tumor Dataset](https://www.kaggle.com/code/anupbarman117/train-8-models-on-brain-tumor-dataset) | Benchmarking 8 models across 6 families: Logistic Regression, KNN (`k=7`), SVM (RBF), Gaussian Naive Bayes, Random Forest, XGBoost, MLP Classifier, and Fine-Tuned MobileNetV2 CNN |
| **3. Tuning & XAI** | [Brain Tumor Tuning Explainability](https://www.kaggle.com/code/anupbarman117/brain-tumor-tuning-explainability) | Hyperparameter tuning (SVM, XGBoost, Random Forest), Grad-CAM spatial overlays, SHAP feature importance, and final held-out test evaluation |

### Production Model Metrics (Fine-Tuned MobileNetV2 CNN)

| Metric | Test Set Score |
| :--- | :---: |
| **Test Accuracy** | **98.36%** |
| **Test ROC-AUC** | **0.9992** |
| **Macro F1** | **98.33%** |
| **Macro Recall** | **98.51%** |

*Note: Tuned SVM (RBF) achieved `98.19%` test accuracy on tabular features; MobileNetV2 was selected for deployment because it achieved the highest overall test accuracy (`98.36%`) and ROC-AUC (`0.9992`), and supports direct spatial Grad-CAM interpretability on MRI images.*

---

## Repository Structure

```text
brain-tumor-app/
├── .streamlit/
│   └── config.toml                 # Streamlit theme and UI configuration
├── sample_mris/                    # 5 unseen sample MRI scans for quick testing
│   ├── sample_1_brain_tumor.png
│   ├── sample_2_brain_tumor.png
│   ├── sample_3_brain_tumor.png
│   ├── sample_4_healthy.png
│   └── sample_5_healthy.png
├── app.py                          # Streamlit web app, Grad-CAM, signal extraction & report UI
├── best_cnn_mobilenetv2.keras      # Fine-tuned MobileNetV2 Keras model artifact
├── label_encoder.joblib            # Fitted scikit-learn LabelEncoder ('Brain Tumor', 'Healthy')
├── requirements.txt                # Python dependencies for Streamlit Community Cloud
├── .gitignore
└── README.md
```

---

## Running Locally

1. **Clone the repository**

   ```bash
   git clone https://github.com/anup-barman/brain-tumor-app.git
   cd brain-tumor-app
   ```

2. **Create a virtual environment and install dependencies**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit app**

   ```bash
   streamlit run app.py
   ```

---

## Project Team

**CSE431 Machine Learning (Fall 2026)**

| Member | Student ID | Role |
| :--- | :---: | :--- |
| **Sumona Sharmin Riya** | `232-15-429` | Problem statement, background, related work |
| **Nusrat Jahan Sheen** | `232-15-313` | Dataset, EDA, preprocessing & feature engineering |
| **Afia Fahmida** | `232-15-758` | 8-model development & evaluation |
| **Anup Barman** | `232-15-868` | Hyperparameter tuning & explainability |
| **Arpita Rahman** | `232-15-778` | Working Streamlit application & final testing |
