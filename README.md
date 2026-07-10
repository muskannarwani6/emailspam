# 🛡️ Enterprise Spam Analytics Core Suite

An advanced, production-grade Natural Language Processing (NLP) Email Spam Detection Pipeline and High-Fidelity Data Analytics Dashboard. Designed to meet the requirements of an elite final year Data Analyst internship thesis.

## 🚀 Key Features

1. **Multi-Model Live Comparison**: Run text queries concurrently against three tuned classifier architectures:
   * **Naive Bayes** (Probabilistic baseline)
   * **Logistic Regression** (Linear log-odds attribution)
   * **Random Forest** (Non-linear ensemble)
2. **Word-Level Explainable AI (XAI)**: Visualizes local token feature contributions dynamically, highlighting spam indicator tokens in red and ham vocabulary indicators in green.
3. **Cognitive Sentiment Analysis**: Evaluates email context and sentiment polarity (Positive, Negative, Neutral) to supplement metadata classification.
4. **Generative AI Co-Pilot Workspace**: Automatically triggered on safe (HAM) emails to extract intent (e.g., Scheduling, Deliverables) and auto-generate copyable, context-aware email replies.
5. **Interactive Benchmarking & SLA Tuning**: Demonstrates decision boundary threshold optimization curves keeping the False Positive Rate (FPR) strictly below **0.1%** to protect critical business communications.

---

## 📊 Model Performance Matrix (SLA Tuned)

By shifting probability thresholds to enforce a **<0.1% False Positive Rate (FPR)** constraint:

| Classifier Variant | Accuracy | Precision | Recall (TPR) | Macro F1 | Tuned Limit |
|---|---|---|---|---|---|
| **Naive Bayes** | 97.75% | 99.21% | 83.89% | 90.91% | 0.7529 |
| **Logistic Regression** | 97.66% | 99.20% | 83.22% | 90.51% | 0.6598 |
| **Random Forest** | 96.58% | 99.07% | 71.81% | 83.27% | 0.4937 |

---

## 🛠️ Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/muskannarwani6/emailspam.git
   cd emailspam
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run Model Training & Threshold Tuning**:
   ```bash
   python src/registry.py
   ```

4. **Launch the Dashboard**:
   ```bash
   streamlit run app.py
   ```

---

## 📁 Repository Structure

```
├── data/
│   └── spam_dataset.csv          # Preprocessed SMS/Email Spam Corpus
├── models/
│   ├── vectorizer.joblib         # Fitted TF-IDF Vectorizer (max_features=5000)
│   ├── model_nb.joblib           # Trained Naive Bayes Classifier
│   ├── model_lr.joblib           # Trained Logistic Regression Classifier
│   ├── model_rf.joblib           # Trained Random Forest Classifier
│   └── evaluation_results.json   # Pre-computed validation metrics & ROC curves
├── notebooks/
│   ├── analytics.ipynb           # Precision-Recall & Threshold Tuning Analytics
│   └── exploration.ipynb         # Baseline EDA and modeling
├── src/
│   ├── pipeline.py               # Text cleaning pipeline
│   └── registry.py               # Model training registry & threshold optimizer
├── app.py                        # Streamlit multi-tab executive dashboard
└── requirements.txt              # Standardized python dependencies
```
