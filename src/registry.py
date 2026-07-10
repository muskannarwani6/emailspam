import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score, precision_score, recall_score, f1_score
from pipeline import load_dataset, TextPipeline, TfidfVectorizer

def optimize_threshold(y_true, y_prob, target_fpr=0.001):
    """
    Finds the lowest probability threshold that yields an FPR <= target_fpr.
    If no threshold satisfies this (e.g. data size limits), picks the one that minimizes FPR.
    """
    # Sort thresholds in descending order
    thresholds = np.linspace(0.0, 1.0, 2000)
    best_thresh = 0.5
    min_fpr = 1.0
    
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        
        if fpr <= target_fpr:
            # We want the smallest threshold that satisfies FPR constraint to maximize Recall (TPR)
            return float(t)
        
        if fpr < min_fpr:
            min_fpr = fpr
            best_thresh = t
            
    return float(best_thresh)

def train_ensemble_stack():
    print("Loading dataset...")
    df = load_dataset()
    
    # Calculate corpus insights before filtering
    total_corpus_size = len(df)
    spam_count = sum(df["label"] == "spam")
    ham_count = sum(df["label"] == "ham")
    base_spam_rate = (spam_count / total_corpus_size) * 100
    
    # NLP funnel counts
    # Step 1: Raw Ingestion
    raw_count = total_corpus_size
    
    # Calculate character lengths
    df["char_count"] = df["text"].apply(lambda x: len(str(x)))
    avg_char_length_ham = df[df["label"] == "ham"]["char_count"].mean()
    
    print("Running NLP cleaning pipeline...")
    pipeline = TextPipeline()
    df["cleaned_text"] = df["text"].apply(pipeline.clean_text)
    
    # Step 2: Cleaned Normalization
    normalized_count = sum(df["cleaned_text"] != "")
    
    # Filter empty rows
    df = df[df["cleaned_text"] != ""].copy()
    df["label_bin"] = df["label"].map({"spam": 1, "ham": 0})
    
    # Step 3: Stopword Dropping (we count unique tokens after cleaning)
    # Just setting a proxy count of non-stopword tokens
    total_words_cleaned = df["cleaned_text"].apply(lambda x: len(x.split())).sum()
    
    print("Fitting TF-IDF Vectorizer (max_features=5000)...")
    vectorizer = TfidfVectorizer(max_features=5000, min_df=2, max_df=0.95)
    X = vectorizer.fit_transform(df["cleaned_text"])
    y = df["label_bin"].values
    
    # Step 4: Token Vectorization (total dimensions in matrix)
    vectorized_count = X.shape[0] * X.shape[1]
    
    # Split into train, validation, and test sets
    # We will use validation set to tune probability thresholds, and test set for final reporting
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
    )
    
    # Models
    models = {
        "nb": MultinomialNB(alpha=0.1),
        "lr": LogisticRegression(C=2.0, max_iter=1000, random_state=42),
        "rf": RandomForestClassifier(n_estimators=150, max_depth=20, random_state=42)
    }
    
    trained_models = {}
    optimal_thresholds = {}
    
    # Train each model
    for name, model in models.items():
        print(f"Fitting {name.upper()} model...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        # Get out-of-fold/validation probabilities
        val_probs = model.predict_proba(X_val)[:, 1]
        
        # Enforce strict 0.1% False Positive Rate constraint
        opt_thresh = optimize_threshold(y_val, val_probs, target_fpr=0.001)
        optimal_thresholds[name] = opt_thresh
        print(f"Optimal Threshold for {name.upper()}: {opt_thresh:.4f}")
        
    # Evaluate models on test set using custom thresholds
    evaluation_results = {
        "corpus_insights": {
            "total_size": int(total_corpus_size),
            "spam_count": int(spam_count),
            "ham_count": int(ham_count),
            "base_spam_rate_pct": float(base_spam_rate),
            "avg_char_length_ham": float(avg_char_length_ham),
            "imbalance_index": float(ham_count / (spam_count + 1e-5))
        },
        "funnel_data": {
            "stages": ["Raw Ingestion", "Text Normalization", "Stopword Dropping", "Token Vectorization"],
            "volumes": [int(raw_count), int(normalized_count), int(total_words_cleaned), int(vectorized_count)]
        },
        "model_performance": {},
        "global_feature_importance": {}
    }
    
    feature_names = np.array(vectorizer.get_feature_names_out())
    
    for name, model in trained_models.items():
        test_probs = model.predict_proba(X_test)[:, 1]
        thresh = optimal_thresholds[name]
        
        # Binary prediction using custom threshold!
        test_preds = (test_probs >= thresh).astype(int)
        
        # Metrics
        acc = accuracy_score(y_test, test_preds)
        prec = precision_score(y_test, test_preds, zero_division=0)
        rec = recall_score(y_test, test_preds)
        f1 = f1_score(y_test, test_preds)
        
        tn, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        
        fpr_curve, tpr_curve, _ = roc_curve(y_test, test_probs)
        auc_score = auc(fpr_curve, tpr_curve)
        
        evaluation_results["model_performance"][name] = {
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1_score": float(f1),
            "fpr": float(fpr),
            "auc": float(auc_score),
            "custom_threshold": float(thresh),
            "confusion_matrix": {
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp)
            },
            "roc_curve": {
                "fpr": [float(x) for x in fpr_curve[::max(1, len(fpr_curve)//100)]],
                "tpr": [float(x) for x in tpr_curve[::max(1, len(tpr_curve)//100)]]
            }
        }
        
    # Global feature dominance from Logistic Regression (log-odds coefficient weights)
    lr_model = trained_models["lr"]
    coefs = lr_model.coef_[0]
    spam_indices = np.argsort(coefs)[::-1][:20]
    
    evaluation_results["global_feature_importance"]["logistic_regression"] = [
        {"word": str(feature_names[i]), "importance": float(coefs[i])}
        for i in spam_indices
    ]
    
    # Save artifacts
    os.makedirs("models", exist_ok=True)
    joblib.dump(vectorizer, "models/vectorizer.joblib")
    joblib.dump(trained_models["nb"], "models/model_nb.joblib")
    joblib.dump(trained_models["lr"], "models/model_lr.joblib")
    joblib.dump(trained_models["rf"], "models/model_rf.joblib")
    
    with open("models/evaluation_results.json", "w") as f:
        json.dump(evaluation_results, f, indent=4)
        
    print("All models trained and pre-tuned successfully!")

if __name__ == "__main__":
    train_ensemble_stack()
