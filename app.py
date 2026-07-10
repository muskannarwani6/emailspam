import re
import os
import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from src.pipeline import TextPipeline

# Page setup for premium executive layout
st.set_page_config(
    page_title="Enterprise Spam Analytics Core Suite",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for high-fidelity visual design matching image_9a4247.png & image_9a4281.png
st.markdown("""
<style>
    /* Dark canvas layout */
    .stApp {
        background-color: #0A0E17;
        color: #E2E8F0;
    }
    
    /* Headers and typography styling */
    h1, h2, h3, h4, h5, h6 {
        color: #17E9E1 !important;
        font-family: 'Inter', sans-serif;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    
    /* Rigid grid container card alignment */
    .card-container {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 6px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    
    /* Metric Card specifics */
    .metric-card {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 6px;
        padding: 16px;
        text-align: left;
        margin-bottom: 15px;
    }
    .metric-card-label {
        font-size: 0.8rem;
        color: #94A3B8;
        text-transform: uppercase;
        font-weight: 600;
        letter-spacing: 0.05em;
    }
    .metric-card-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #17E9E1;
        margin: 5px 0;
    }
    .metric-card-footer {
        font-size: 0.75rem;
        color: #64748B;
    }
    
    /* Accent text colors */
    .text-cyan {
        color: #17E9E1;
    }
    .text-red {
        color: #EF4444;
    }
    .text-muted {
        color: #94A3B8;
    }
    
    /* Highlight tokens inside XAI panel */
    .token-xai-spam {
        background-color: rgba(239, 68, 68, 0.15);
        border: 1px solid #EF4444;
        border-radius: 3px;
        padding: 1px 4px;
        color: #FCA5A5;
        font-weight: 600;
        display: inline-block;
        margin: 1px;
    }
    .token-xai-ham {
        background-color: rgba(23, 233, 225, 0.1);
        border: 1px solid #17E9E1;
        border-radius: 3px;
        padding: 1px 4px;
        color: #99F6E4;
        font-weight: 600;
        display: inline-block;
        margin: 1px;
    }
    .token-plain {
        display: inline-block;
        margin: 1px;
    }
    
    /* Interactive Sidebar adjustments */
    [data-testid="stSidebar"] {
        background-color: #070A10;
        border-right: 1px solid #1E293B;
    }
</style>
""", unsafe_allow_html=True)

# Cache model resources for performance stability
@st.cache_resource
def load_assets():
    try:
        vectorizer = joblib.load("models/vectorizer.joblib")
        model_nb = joblib.load("models/model_nb.joblib")
        model_lr = joblib.load("models/model_lr.joblib")
        model_rf = joblib.load("models/model_rf.joblib")
        
        with open("models/evaluation_results.json", "r") as f:
            eval_results = json.load(f)
            
        return vectorizer, model_nb, model_lr, model_rf, eval_results
    except Exception as e:
        st.error(f"Failed to load model registry artifacts: {e}")
        st.info("Ensure the training script has been executed to generate models: `python src/registry.py`")
        return None, None, None, None, None

vectorizer, model_nb, model_lr, model_rf, eval_results = load_assets()

# Sidebar Control Center
st.sidebar.markdown("<h2 style='color: #17E9E1; margin-bottom:5px;'>🛡️ Spam Suite</h2>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='font-size:0.8rem; color:#94A3B8; margin-top:0;'>Enterprise NLP Analytics Stack</p>", unsafe_allow_html=True)
st.sidebar.markdown("---")

menu_selection = st.sidebar.radio(
    "Control Panel Views",
    ["Executive Insights", "Inference & XAI Studio", "Ensemble Benchmarking"]
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    <div style='background-color:#111827; border: 1px solid #1E293B; border-radius:6px; padding:12px; font-size:0.8rem;'>
        <b style='color:#17E9E1;'>Pipeline SLA Rules:</b><br>
        <span style='color:#94A3B8;'>Target FPR:</span> &lt; 0.1%<br>
        <span style='color:#94A3B8;'>Current Vectorizer:</span> TF-IDF 5000 Max Features
    </div>
    """,
    unsafe_allow_html=True
)

# Text classification helper functions
def extract_email_intent(text: str) -> str:
    lower_text = text.lower()
    if any(w in lower_text for w in ["meeting", "schedule", "call", "zoom", "meet"]):
        return "Meeting Scheduling"
    elif any(w in lower_text for w in ["report", "slides", "data", "sheet", "deliverable", "presentation"]):
        return "Project Deliverables"
    elif any(w in lower_text for w in ["delivered", "package", "shipping", "amazon", "track"]):
        return "Delivery Update"
    elif any(w in lower_text for w in ["invoice", "payment", "bank", "billing", "wire", "account"]):
        return "Financial Transaction"
    elif any(w in lower_text for w in ["birthday", "wishes", "congrats", "celebrate"]):
        return "Social Greeting"
    return "General Query"

def calculate_cognitive_sentiment(text: str) -> tuple:
    positive_words = {"agree", "verify", "safe", "success", "thanks", "great", "good", "excellent", "awesome", "completed", "achieved", "welcome", "best", "pleasure"}
    negative_words = {"suspended", "compromised", "urgent", "warning", "risk", "fail", "error", "bad", "threat", "fake", "scam", "claim", "limit", "immediate"}
    
    words = re.findall(r'\b\w+\b', text.lower())
    pos_count = sum(1 for w in words if w in positive_words)
    neg_count = sum(1 for w in words if w in negative_words)
    
    total = pos_count + neg_count
    if total == 0:
        return "Neutral", 0.0, "#94A3B8"
    
    polarity = (pos_count - neg_count) / (total + 1)
    if polarity > 0.1:
        return "Positive", polarity, "#17E9E1"
    elif polarity < -0.1:
        return "Negative", polarity, "#EF4444"
    return "Neutral", polarity, "#94A3B8"

if eval_results is None:
    st.warning("Please verify the model registry folder is present.")
else:
    # ----------------------------------------------------
    # VIEW 1: EXECUTIVE INSIGHTS
    # ----------------------------------------------------
    if menu_selection == "Executive Insights":
        st.markdown("<h1 style='margin-bottom: 2px;'>Enterprise Data Insights & Corpus Metrics</h1>", unsafe_allow_html=True)
        st.markdown("<p style='color: #94A3B8; margin-top: 0;'>Corpus overview, data sanitization metrics, and feature distribution.</p>", unsafe_allow_html=True)
        
        # 4-Column Metric Grid
        insights = eval_results["corpus_insights"]
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(
                f"""
                <div class='metric-card'>
                    <div class='metric-card-label'>Total Corpus Size</div>
                    <div class='metric-card-value'>{insights['total_size']:,}</div>
                    <div class='metric-card-footer'>Emails Ingested</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with col2:
            st.markdown(
                f"""
                <div class='metric-card'>
                    <div class='metric-card-label'>Imbalance Index</div>
                    <div class='metric-card-value'>{insights['imbalance_index']:.2f}x</div>
                    <div class='metric-card-footer'>Ham vs. Spam Ratio</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with col3:
            st.markdown(
                f"""
                <div class='metric-card'>
                    <div class='metric-card-label'>Avg Ham Char Count</div>
                    <div class='metric-card-value'>{insights['avg_char_length_ham']:.1f}</div>
                    <div class='metric-card-footer'>Character Ingestion Size</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with col4:
            st.markdown(
                f"""
                <div class='metric-card'>
                    <div class='metric-card-label'>Corporate SLA Risk</div>
                    <div class='metric-card-value' style='color:#17E9E1;'>MINIMAL</div>
                    <div class='metric-card-footer'>Tuned FPR Target &lt; 0.1%</div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
        # Section Divider
        st.markdown("<br>", unsafe_allow_html=True)
        funnel_col, dominance_col = st.columns([1, 1])
        
        with funnel_col:
            st.markdown("### Ingestion Processing Funnel")
            funnel_data = eval_results["funnel_data"]
            fig_funnel = go.Figure(go.Funnel(
                y=funnel_data["stages"],
                x=funnel_data["volumes"],
                textinfo="value+percent initial",
                marker=dict(color=["#0F172A", "#1E293B", "#334155", "#17E9E1"])
            ))
            fig_funnel.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#E2E8F0',
                margin=dict(l=40, r=40, t=10, b=20),
                height=350
            )
            st.plotly_chart(fig_funnel, use_container_width=True)
            
        with dominance_col:
            st.markdown("### Global Feature Dominance (Top 20)")
            global_importance = eval_results["global_feature_importance"]["logistic_regression"]
            feat_df = pd.DataFrame(global_importance).sort_values("importance", ascending=True)
            
            fig_feat = px.bar(
                feat_df, x="importance", y="word", orientation="h",
                labels={"importance": "Attribution Coefficient Weight", "word": "Token"},
                color_discrete_sequence=["#17E9E1"]
            )
            fig_feat.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#E2E8F0',
                margin=dict(l=20, r=20, t=10, b=20),
                height=350
            )
            fig_feat.update_xaxes(gridcolor='#1E293B')
            st.plotly_chart(fig_feat, use_container_width=True)
            
    # ----------------------------------------------------
    # VIEW 2: INFERENCE & XAI STUDIO
    # ----------------------------------------------------
    elif menu_selection == "Inference & XAI Studio":
        st.markdown("<h1>Simultaneous Inference & Explainable AI Studio</h1>", unsafe_allow_html=True)
        st.markdown("<p style='color: #94A3B8; margin-top: 0;'>Evaluate texts against multiple models optimized for SLA performance constraints.</p>", unsafe_allow_html=True)
        
        sample_query = "URGENT NOTICE: Your bank credential security is compromised. Click this link immediately to confirm."
        user_text = st.text_area("Input email query string:", value=sample_query, height=100)
        
        if st.button("Execute Pipeline Ingestion"):
            if not user_text.strip():
                st.warning("Please enter text coordinates to process.")
            else:
                # Run preprocessing
                pipeline_obj = TextPipeline()
                cleaned_text = pipeline_obj.clean_text(user_text)
                
                # Vectorize
                vec_in = vectorizer.transform([cleaned_text])
                dense_in = vec_in.toarray()[0]
                
                # Fetch thresholds
                perf = eval_results["model_performance"]
                nb_thresh = perf["nb"]["custom_threshold"]
                lr_thresh = perf["lr"]["custom_threshold"]
                rf_thresh = perf["rf"]["custom_threshold"]
                
                # Get probabilities
                nb_prob = model_nb.predict_proba(vec_in)[0][1]
                lr_prob = model_lr.predict_proba(vec_in)[0][1]
                rf_prob = model_rf.predict_proba(vec_in)[0][1]
                
                # Apply custom thresholds!
                nb_verdict = "SPAM" if nb_prob >= nb_thresh else "HAM"
                lr_verdict = "SPAM" if lr_prob >= lr_thresh else "HAM"
                rf_verdict = "SPAM" if rf_prob >= rf_thresh else "HAM"
                
                # Helper for boundary-based confidence level
                def get_confidence_lbl(prob, thresh):
                    dist = abs(prob - thresh)
                    if dist > 0.3: return "High"
                    if dist > 0.15: return "Medium"
                    return "Low"
                
                nb_conf = get_confidence_lbl(nb_prob, nb_thresh)
                lr_conf = get_confidence_lbl(lr_prob, lr_thresh)
                rf_conf = get_confidence_lbl(rf_prob, rf_thresh)
                
                # Side-by-Side Model Outcome layout
                col_nb, col_lr, col_rf = st.columns(3)
                
                with col_nb:
                    c_style = "border-top: 3px solid #EF4444;" if nb_verdict == "SPAM" else "border-top: 3px solid #17E9E1;"
                    v_color = "#EF4444" if nb_verdict == "SPAM" else "#17E9E1"
                    st.markdown(
                        f"""
                        <div class='metric-card' style='{c_style}'>
                            <div class='metric-card-label'>Naive Bayes Verdict</div>
                            <div class='metric-card-value' style='color:{v_color};'>{nb_verdict}</div>
                            <div class='metric-card-footer'>
                                Prob: {nb_prob*100:.1f}% | Conf: {nb_conf}<br>
                                <span style='font-size:0.7rem; color:#475569;'>SLA Limit: {nb_thresh:.3f}</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                with col_lr:
                    c_style = "border-top: 3px solid #EF4444;" if lr_verdict == "SPAM" else "border-top: 3px solid #17E9E1;"
                    v_color = "#EF4444" if lr_verdict == "SPAM" else "#17E9E1"
                    st.markdown(
                        f"""
                        <div class='metric-card' style='{c_style}'>
                            <div class='metric-card-label'>Logistic Regression Verdict</div>
                            <div class='metric-card-value' style='color:{v_color};'>{lr_verdict}</div>
                            <div class='metric-card-footer'>
                                Prob: {lr_prob*100:.1f}% | Conf: {lr_conf}<br>
                                <span style='font-size:0.7rem; color:#475569;'>SLA Limit: {lr_thresh:.3f}</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                with col_rf:
                    c_style = "border-top: 3px solid #EF4444;" if rf_verdict == "SPAM" else "border-top: 3px solid #17E9E1;"
                    v_color = "#EF4444" if rf_verdict == "SPAM" else "#17E9E1"
                    st.markdown(
                        f"""
                        <div class='metric-card' style='{c_style}'>
                            <div class='metric-card-label'>Random Forest Verdict</div>
                            <div class='metric-card-value' style='color:{v_color};'>{rf_verdict}</div>
                            <div class='metric-card-footer'>
                                Prob: {rf_prob*100:.1f}% | Conf: {rf_conf}<br>
                                <span style='font-size:0.7rem; color:#475569;'>SLA Limit: {rf_thresh:.3f}</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    
                # XAI and Sentiment Split Row
                st.markdown("<br>", unsafe_allow_html=True)
                xai_col, metrics_side_col = st.columns([3, 2])
                
                # Fetch Local Token attribution values
                lr_coefs = model_lr.coef_[0]
                vocab = vectorizer.get_feature_names_out()
                coef_map = dict(zip(vocab, lr_coefs))
                
                indices = vec_in.nonzero()[1]
                local_contribs = []
                for idx in indices:
                    word = vocab[idx]
                    tfidf_val = dense_in[idx]
                    coef = coef_map.get(word, 0.0)
                    local_contribs.append({"word": word, "score": tfidf_val * coef})
                    
                local_df = pd.DataFrame(local_contribs)
                
                with xai_col:
                    st.markdown("### Local Explainable AI (XAI) Highlights")
                    
                    # Highlight string creation
                    score_lookup = {item["word"]: item["score"] for item in local_contribs}
                    original_tokens = re.findall(r'\b\w+\b|\S', user_text)
                    
                    html_elements = []
                    for w in original_tokens:
                        clean_w = pipeline_obj.clean_text(w)
                        if clean_w in score_lookup:
                            score = score_lookup[clean_w]
                            if score > 0.02:
                                html_elements.append(f"<span class='token-xai-spam'>{w}</span>")
                            elif score < -0.02:
                                html_elements.append(f"<span class='token-xai-ham'>{w}</span>")
                            else:
                                html_elements.append(f"<span class='token-plain'>{w}</span>")
                        else:
                            html_elements.append(f"<span class='token-plain'>{w}</span>")
                            
                    st.markdown(
                        f"""
                        <div style='background-color:#111827; border: 1px solid #1E293B; border-radius:6px; padding:20px; font-family:monospace; font-size:1rem; line-height:1.6;'>
                            {" ".join(html_elements)}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    
                    # System Explanation Paragraph
                    st.markdown("#### System Logic Attribution Report")
                    top_spam_tokens = []
                    top_ham_tokens = []
                    for item in sorted(local_contribs, key=lambda x: x["score"], reverse=True):
                        if item["score"] > 0.02:
                            top_spam_tokens.append(f"'{item['word']}'")
                        elif item["score"] < -0.02:
                            top_ham_tokens.append(f"'{item['word']}'")
                            
                    if lr_verdict == "SPAM":
                        explain_p = f"The email was flagged as <b>SPAM</b>. The decision boundary was exceeded due to the presence of highly suspicious tokens: {', '.join(top_spam_tokens[:3])}."
                    else:
                        explain_p = f"The email was cleared as <b>HAM</b>. The email layout behaves conversantly, characterized by standard vocabulary anchors: {', '.join(top_ham_tokens[:3]) if top_ham_tokens else 'none'}."
                    st.markdown(f"<p style='font-size:0.95rem; line-height:1.4;'>{explain_p}</p>", unsafe_allow_html=True)
                    
                with metrics_side_col:
                    st.markdown("### Sentiment & Local Attribution")
                    
                    # Cognitive Sentiment Card
                    sent_val, polarity, color = calculate_cognitive_sentiment(user_text)
                    st.markdown(
                        f"""
                        <div class='metric-card' style='border-left: 4px solid {color};'>
                            <div class='metric-card-label'>Cognitive Sentiment Polarity</div>
                            <div class='metric-card-value' style='color:{color}; font-size: 1.5rem;'>{sent_val}</div>
                            <div class='metric-card-footer'>Polarity score index: {polarity:.2f}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    
                    # Top 5 Local Influence plot
                    if not local_df.empty:
                        local_df["abs_score"] = local_df["score"].abs()
                        top_5 = local_df.sort_values("abs_score", ascending=False).head(5)
                        top_5 = top_5.sort_values("score", ascending=True)
                        top_5["attribution"] = top_5["score"].apply(lambda x: "Spam Indicator" if x > 0 else "Ham Indicator")
                        
                        fig_local_bar = px.bar(
                            top_5, x="score", y="word", orientation="h", color="attribution",
                            color_discrete_map={"Spam Indicator": "#EF4444", "Ham Indicator": "#17E9E1"},
                            labels={"score": "Weight Contribution", "word": "Token"}
                        )
                        fig_local_bar.update_layout(
                            paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(0,0,0,0)',
                            font_color='#E2E8F0',
                            showlegend=False,
                            margin=dict(l=20, r=20, t=10, b=10),
                            height=220
                        )
                        fig_local_bar.update_xaxes(gridcolor='#1E293B')
                        st.plotly_chart(fig_local_bar, use_container_width=True)
                        
                # Conditional Generative AI Co-Pilot Space (Active only if primary verdict is HAM)
                if lr_verdict == "HAM":
                    st.markdown("---")
                    st.markdown("### Generative AI Co-Pilot Workspace")
                    
                    intent = extract_email_intent(user_text)
                    
                    # Simulated Intent generation
                    if intent == "Meeting Scheduling":
                        summary = "Sender is initiating contact to coordinate agenda scheduling, availability, or online meeting links."
                        reply_code = (
                            "Subject: Re: Meeting Schedule Coordination\n\n"
                            "Hi,\n\n"
                            "Thanks for reaching out. I have reviewed my calendar. I am available to meet. Please send a calendar invitation with link details.\n\n"
                            "Regards,\n"
                            "[Your Name]"
                        )
                    elif intent == "Project Deliverables":
                        summary = "Sender is requesting deliverables, status documentation updates, or file submissions."
                        reply_code = (
                            "Subject: Re: Project Deliverables Update\n\n"
                            "Hi,\n\n"
                            "Thank you for the note. I am currently reviewing the assets and will share the draft updates shortly.\n\n"
                            "Regards,\n"
                            "[Your Name]"
                        )
                    else:
                        summary = "The message represents standard operational transactional communications."
                        reply_code = (
                            "Subject: Re: Your Inquiry\n\n"
                            "Hi,\n\n"
                            "Thanks for the email. I have received the information and will process the details. I will keep you posted.\n\n"
                            "Regards,\n"
                            "[Your Name]"
                        )
                        
                    sum_col, reply_col = st.columns([1, 1])
                    with sum_col:
                        st.markdown(
                            f"""
                            <div style='background-color:#111827; border: 1px solid #1E293B; border-radius:6px; padding:15px;'>
                                <span class='metric-card-label'>AI-Synthesized Summary</span>
                                <p style='font-size:0.95rem; margin-top:5px; line-height:1.4;'>{summary}</p>
                                <span class='metric-card-label'>Detected Intent:</span> <span class='text-cyan'>{intent}</span>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                    with reply_col:
                        st.markdown("<span class='metric-card-label'>Context-Aware Suggestion (Copyable)</span>", unsafe_allow_html=True)
                        st.code(reply_code, language="text")

    # ----------------------------------------------------
    # VIEW 3: ENSEMBLE BENCHMARKING
    # ----------------------------------------------------
    elif menu_selection == "Ensemble Benchmarking":
        st.markdown("<h1>Ensemble Benchmarking & Validation Matrix</h1>", unsafe_allow_html=True)
        st.markdown("<p style='color: #94A3B8; margin-top: 0;'>Thesis metric validation curves, overlays, and confusion heatmaps.</p>", unsafe_allow_html=True)
        
        # 1. Comparative ROC-AUC Overlay
        roc_panel, heatmap_panel = st.columns([1, 1])
        
        with roc_panel:
            st.markdown("### Comparative ROC-AUC Overlay")
            fig_roc = go.Figure()
            
            perf = eval_results["model_performance"]
            colors = {"nb": "#A64BFF", "lr": "#17E9E1", "rf": "#FF9F43"}
            model_names = {"nb": "Naive Bayes", "lr": "Logistic Regression", "rf": "Random Forest"}
            
            for key, name in model_names.items():
                curve = perf[key]["roc_curve"]
                fig_roc.add_trace(go.Scatter(
                    x=curve["fpr"], y=curve["tpr"],
                    mode='lines',
                    name=f"{name} (AUC: {perf[key]['auc']:.4f})",
                    line=dict(color=colors[key], width=2)
                ))
                
            fig_roc.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1],
                mode='lines',
                name="Baseline / Guess",
                line=dict(color='#64748B', width=1, dash='dash')
            ))
            
            fig_roc.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#E2E8F0',
                xaxis=dict(title="False Positive Rate", gridcolor='#1E293B'),
                yaxis=dict(title="True Positive Rate", gridcolor='#1E293B'),
                margin=dict(l=20, r=20, t=10, b=20),
                height=350,
                legend=dict(x=0.5, y=0.15, xanchor="center")
            )
            st.plotly_chart(fig_roc, use_container_width=True)
            
        with heatmap_panel:
            st.markdown("### Interactive Confusion Heatmap")
            sel_model = st.selectbox("Select Target Architecture:", ["Logistic Regression", "Naive Bayes", "Random Forest"])
            model_key = {"Logistic Regression": "lr", "Naive Bayes": "nb", "Random Forest": "rf"}[sel_model]
            
            cm = perf[model_key]["confusion_matrix"]
            cm_arr = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
            
            fig_cm = px.imshow(
                cm_arr,
                labels=dict(x="Predicted Class", y="True Class", color="Volume"),
                x=["Ham", "Spam"],
                y=["Ham", "Spam"],
                color_continuous_scale="Tealgrn",
                text_auto=True
            )
            fig_cm.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#E2E8F0',
                margin=dict(l=20, r=20, t=10, b=20),
                height=300
            )
            st.plotly_chart(fig_cm, use_container_width=True)
            
        # Core Performance Table
        st.markdown("---")
        st.markdown("### Thesis Validation Overview Matrix")
        
        tab_rows = []
        for key, name in model_names.items():
            tab_rows.append({
                "Classifier Model Variant": name,
                "Accuracy": f"{perf[key]['accuracy']:.4f}",
                "Precision": f"{perf[key]['precision']:.4f}",
                "Recall (TPR)": f"{perf[key]['recall']:.4f}",
                "Macro F1-Score": f"{perf[key]['f1_score']:.4f}",
                "False Positive Rate (FPR)": f"{perf[key]['fpr']*100:.3f}%",
                "Tuned Decision Limit": f"{perf[key]['custom_threshold']:.4f}"
            })
            
        df_table = pd.DataFrame(tab_rows)
        st.table(df_table)
