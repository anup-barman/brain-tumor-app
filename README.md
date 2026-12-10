# Brain MRI Screening Tool

A web app for screening brain MRI scans for possible tumors, highlighting the area the model focused on, and generating a plain-English summary report.

**Live App:** [brain-tumor-detection-group08.streamlit.app](https://brain-tumor-detection-group08.streamlit.app/)

> **Note:** This is an academic machine learning prototype, not a certified medical device. All results should be reviewed by a qualified radiologist or physician.

---

## What the App Does

- **Easy Scan Input:** Upload your own brain MRI (`JPG`, `PNG`, or `TIF`) or test with 5 unseen sample scans in the **Scan Controls** sidebar.
- **Visual Region Highlight:** Shows the original scan side by side with a Grad-CAM overlay (with adjustable opacity) pointing to the region behind the prediction.
- **Plain-English Summary:** Explains the result clearly under **Focus Area**, **Visual Notes**, and **Recommended Next Step**, with a one-click **Download Report (.txt)** button.
- **Technical Details (Optional):** Expands on demand to show exact class probabilities, a probability pie chart, and image metrics for technical reviewers.

---

## Model & Notebooks

The deployed model (`best_cnn_mobilenetv2.keras`) was trained and evaluated across three Kaggle notebooks on a deduplicated MRI dataset (`preetviradiya/brian-tumor-dataset`):

1. **[Brain Tumor Preprocess and Features](https://www.kaggle.com/code/anupbarman117/brain-tumor-preprocess-and-features)** — Removed 544 exact duplicates (4,056 unique scans), built a 70/15/15 split (`2,839 / 608 / 609`), and prepared 224×224 RGB images plus radiomic and embedding features.
2. **[Train 8 Models on Brain Tumor Dataset](https://www.kaggle.com/code/anupbarman117/train-8-models-on-brain-tumor-dataset)** — Benchmarked 8 models across 6 families. Fine-tuned **MobileNetV2** performed best on the 609 held-out test scans: **98.36% accuracy**, **98.33% Macro F1**, **98.51% Macro Recall**, and **0.9992 ROC-AUC**.
3. **[Brain Tumor Tuning Explainability](https://www.kaggle.com/code/anupbarman117/brain-tumor-tuning-explainability)** — Tuned top tabular models (SVM, XGBoost, Random Forest), compared them against MobileNetV2, and verified predictions with SHAP and Grad-CAM.

---

## Run Locally

```bash
git clone https://github.com/anup-barman/brain-tumor-app.git
cd brain-tumor-app
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

### Main Files

- `app.py` — Streamlit interface, Grad-CAM overlay, clinical summary, and report export
- `best_cnn_mobilenetv2.keras` — Fine-tuned MobileNetV2 model
- `label_encoder.joblib` — Class label encoder (`Brain Tumor`, `Healthy`)
- `sample_mris/` — 5 unseen sample MRI scans for quick testing
- `.streamlit/config.toml` — Light clinical theme settings

---

## Project Team

| Member | Student ID | Role |
| :--- | :---: | :--- |
| Sumona Sharmin Riya | `232-15-429` | Problem statement, background, related work |
| Nusrat Jahan Sheen | `232-15-313` | Dataset, EDA, preprocessing & feature engineering |
| Afia Fahmida | `232-15-758` | 8-model development & evaluation |
| Anup Barman | `232-15-868` | Hyperparameter tuning & explainability |
| Arpita Rahman | `232-15-778` | Working Streamlit application & final testing |
