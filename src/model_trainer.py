import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from data_preprocessing import load_dataset, TextPreprocessor, TfidfVectorizer

def train_and_evaluate():
    print("Loading dataset...")
    df = load_dataset()
    
    # Calculate corpus insights before filtering too much
    total_corpus_size = len(df)
    spam_count = sum(df["label"] == "spam")
    ham_count = sum(df["label"] == "ham")
    base_spam_rate = (spam_count / total_corpus_size) * 100
    
    # Calculate average word count before cleaning (raw email length)
    df["word_count"] = df["text"].apply(lambda x: len(str(x).split()))
    avg_word_length_spam = df[df["label"] == "spam"]["word_count"].mean()
    avg_word_length_ham = df[df["label"] == "ham"]["word_count"].mean()
    
    print("Preprocessing text data...")
    preprocessor = TextPreprocessor()
    df["cleaned_text"] = df["text"].apply(preprocessor.clean_text)
    
    # Remove any rows that became empty after cleaning
    df = df[df["cleaned_text"] != ""].copy()
    
    # Convert labels to binary: 1 for spam, 0 for ham
    df["label_bin"] = df["label"].map({"spam": 1, "ham": 0})
    
    print("Fitting TF-IDF Vectorizer...")
    vectorizer = TfidfVectorizer(max_features=2500, min_df=2, max_df=0.95)
    X = vectorizer.fit_transform(df["cleaned_text"])
    y = df["label_bin"].values
    
    # Split into train and test sets (stratified to handle imbalance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Define models
    models = {
        "nb": MultinomialNB(alpha=0.1),
        "lr": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        "rf": RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)
    }
    
    evaluation_results = {
        "corpus_insights": {
            "total_size": int(total_corpus_size),
            "spam_count": int(spam_count),
            "ham_count": int(ham_count),
            "base_spam_rate_pct": float(base_spam_rate),
            "avg_word_length_spam": float(avg_word_length_spam),
            "avg_word_length_ham": float(avg_word_length_ham)
        },
        "model_performance": {},
        "global_feature_importance": {}
    }
    
    trained_models = {}
    
    # Vocabulary list
    feature_names = np.array(vectorizer.get_feature_names_out())
    
    for name, model in models.items():
        print(f"Training {name.upper()} model...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        # Predictions
        y_pred = model.predict(X_test)
        
        # Probabilities
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            # Fallback (NB decision function / proba)
            y_prob = model.predict_proba(X_test)[:, 1]
            
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        
        # False Positive Rate: FP / (FP + TN)
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        
        # ROC Curve
        fpr_curve, tpr_curve, _ = roc_curve(y_test, y_prob)
        auc_score = auc(fpr_curve, tpr_curve)
        
        evaluation_results["model_performance"][name] = {
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1_score": float(f1),
            "fpr": float(fpr),
            "auc": float(auc_score),
            "confusion_matrix": {
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp)
            },
            # Downsample ROC points to keep file size reasonable (max 100 points)
            "roc_curve": {
                "fpr": [float(x) for x in fpr_curve[::max(1, len(fpr_curve)//100)]],
                "tpr": [float(x) for x in tpr_curve[::max(1, len(tpr_curve)//100)]]
            }
        }
    
    # Feature Importances Extraction
    # 1. Logistic Regression Coefficients (indicators of spam vs ham)
    lr_model = trained_models["lr"]
    coefs = lr_model.coef_[0]
    # Sort by positive coefficients (strongest spam indicators)
    spam_indices = np.argsort(coefs)[::-1][:20]
    ham_indices = np.argsort(coefs)[:20]
    
    evaluation_results["global_feature_importance"]["logistic_regression"] = {
        "spam_indicators": [
            {"word": str(feature_names[i]), "coefficient": float(coefs[i])}
            for i in spam_indices
        ],
        "ham_indicators": [
            {"word": str(feature_names[i]), "coefficient": float(coefs[i])}
            for i in ham_indices
        ]
    }
    
    # 2. Random Forest Feature Importance (overall predictive weight)
    rf_model = trained_models["rf"]
    importances = rf_model.feature_importances_
    rf_indices = np.argsort(importances)[::-1][:20]
    
    evaluation_results["global_feature_importance"]["random_forest"] = [
        {"word": str(feature_names[i]), "importance": float(importances[i])}
        for i in rf_indices
    ]
    
    # Save directory
    os.makedirs("models", exist_ok=True)
    
    # Save models & vectorizer
    print("Saving serialized assets...")
    joblib.dump(vectorizer, "models/vectorizer.joblib")
    joblib.dump(trained_models["nb"], "models/model_nb.joblib")
    joblib.dump(trained_models["lr"], "models/model_lr.joblib")
    joblib.dump(trained_models["rf"], "models/model_rf.joblib")
    
    # Save evaluation report JSON
    with open("models/evaluation_results.json", "w") as f:
        json.dump(evaluation_results, f, indent=4)
        
    print("All assets trained, evaluated, and saved successfully in 'models/' directory.")

if __name__ == "__main__":
    train_and_evaluate()
