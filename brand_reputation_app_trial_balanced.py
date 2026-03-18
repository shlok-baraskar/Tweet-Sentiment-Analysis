# Brand Reputation Monitor – Streamlit Web App (Enhanced UI with Imbalance Handling)
# Author: Shlok Baraskar

import streamlit as st
import pandas as pd
import re
import string
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import plotly.graph_objects as go
import plotly.express as px

# ======================
# Custom CSS Styling
# ======================
def load_custom_css():
    st.markdown("""
        <style>
        /* Main background gradient */
        .main {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }
        
        /* Content container styling */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            background: rgba(255, 255, 255, 0.95);
            border-radius: 20px;
            box-shadow: 0 10px 40px rgba(0, 0, 0, 0.2);
        }
        
        /* Header styling */
        h1 {
            color: #2d3748;
            font-weight: 800;
            text-align: center;
            font-size: 3rem !important;
            margin-bottom: 0.5rem;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
        }
        
        /* Subtitle styling */
        .subtitle {
            text-align: center;
            color: #4a5568;
            font-size: 1.2rem;
            margin-bottom: 2rem;
            font-weight: 500;
        }
        
        /* Text area styling */
        .stTextArea textarea {
            border: 3px solid #667eea;
            border-radius: 15px;
            font-size: 1.1rem;
            padding: 15px;
            background: #f7fafc;
            transition: all 0.3s ease;
        }
        
        .stTextArea textarea:focus {
            border-color: #764ba2;
            box-shadow: 0 0 0 3px rgba(118, 75, 162, 0.2);
            background: white;
        }
        
        /* Button styling */
        .stButton > button {
            width: 100%;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            font-size: 1.2rem;
            font-weight: 700;
            padding: 0.75rem 2rem;
            border: none;
            border-radius: 15px;
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
            transition: all 0.3s ease;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
        }
        
        /* Success box styling */
        .success-box {
            background: linear-gradient(135deg, #48bb78 0%, #38a169 100%);
            color: white;
            padding: 1rem;
            border-radius: 12px;
            margin: 1.5rem 0;
            text-align: center;
            font-weight: 600;
            box-shadow: 0 4px 12px rgba(72, 187, 120, 0.3);
        }
        
        /* Sentiment result cards */
        .sentiment-card {
            padding: 2rem;
            border-radius: 20px;
            text-align: center;
            margin: 2rem 0;
            box-shadow: 0 8px 30px rgba(0, 0, 0, 0.15);
            animation: slideIn 0.5s ease;
        }
        
        @keyframes slideIn {
            from {
                opacity: 0;
                transform: translateY(20px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        
        .positive-card {
            background: linear-gradient(135deg, #48bb78 0%, #38a169 100%);
            color: white;
        }
        
        .negative-card {
            background: linear-gradient(135deg, #f56565 0%, #e53e3e 100%);
            color: white;
        }
        
        .neutral-card {
            background: linear-gradient(135deg, #ed8936 0%, #dd6b20 100%);
            color: white;
        }
        
        .sentiment-emoji {
            font-size: 4rem;
            margin-bottom: 1rem;
        }
        
        .sentiment-label {
            font-size: 2rem;
            font-weight: 800;
            margin-bottom: 0.5rem;
            text-transform: uppercase;
            letter-spacing: 2px;
        }
        
        .confidence-score {
            font-size: 1.3rem;
            font-weight: 500;
            opacity: 0.95;
        }
        
        /* Warning box styling */
        .stAlert {
            border-radius: 12px;
            border-left: 5px solid #ed8936;
        }
        
        /* Info section */
        .info-box {
            background: linear-gradient(135deg, #4299e1 0%, #3182ce 100%);
            color: white;
            padding: 1.5rem;
            border-radius: 15px;
            margin: 1rem 0;
            box-shadow: 0 4px 12px rgba(66, 153, 225, 0.3);
        }
        
        /* Label styling */
        .stTextArea label {
            font-size: 1.2rem;
            font-weight: 700;
            color: #2d3748;
            margin-bottom: 0.5rem;
        }
        
        /* Stats box */
        .stats-box {
            background: linear-gradient(135deg, #9f7aea 0%, #805ad5 100%);
            color: white;
            padding: 1rem;
            border-radius: 12px;
            margin: 1rem 0;
            box-shadow: 0 4px 12px rgba(159, 122, 234, 0.3);
        }
        
        /* Footer styling */
        .footer {
            text-align: center;
            color: #718096;
            margin-top: 3rem;
            padding-top: 2rem;
            border-top: 2px solid #e2e8f0;
            font-size: 0.9rem;
        }
        </style>
    """, unsafe_allow_html=True)

# ======================
# Text Cleaning Function
# ======================
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(f"[{string.punctuation}]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ======================
# Model Training with Imbalance Handling
# ======================
@st.cache_resource
def train_model():
    # Load data
    df = pd.read_csv("Tweets.csv")
    df = df[['text', 'airline_sentiment']]
    df.rename(columns={'airline_sentiment': 'sentiment'}, inplace=True)
    df['clean_text'] = df['text'].apply(clean_text)
    
    # Calculate class distribution
    class_dist = df['sentiment'].value_counts()
    class_percentages = df['sentiment'].value_counts(normalize=True) * 100
    
    # Vectorization
    vectorizer = TfidfVectorizer(stop_words='english', max_features=3000)
    X = vectorizer.fit_transform(df["clean_text"])
    y = df["sentiment"]
    
    # Stratified train-test split to maintain class distribution
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Compute class weights to handle imbalance
    classes = np.unique(y_train)
    class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes, class_weights))
    
    # Train model with class weights
    model = LogisticRegression(max_iter=1000, class_weight=class_weight_dict, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    # Get detailed metrics
    report = classification_report(y_test, y_pred, output_dict=True)
    conf_matrix = confusion_matrix(y_test, y_pred, labels=classes)
    
    return model, vectorizer, acc, class_dist, class_percentages, class_weight_dict, report, conf_matrix, classes

# ======================
# Streamlit UI
# ======================
st.set_page_config(
    page_title="Brand Reputation Monitor", 
    page_icon="🎯", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS
load_custom_css()

# Header
st.markdown("<h1>🎯 Brand Reputation Monitor</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>AI-Powered Sentiment Analysis with Imbalance Handling</p>", unsafe_allow_html=True)

# Load model and metrics
with st.spinner("🔄 Loading model and analyzing dataset..."):
    model, vectorizer, acc, class_dist, class_percentages, class_weights, report, conf_matrix, classes = train_model()

# Sidebar for dataset statistics
with st.sidebar:
    st.header("📊 Dataset Statistics")
    
    st.subheader("Class Distribution")
    for sentiment, count in class_dist.items():
        percentage = class_percentages[sentiment]
        st.metric(
            label=f"{sentiment.capitalize()}",
            value=f"{count:,}",
            delta=f"{percentage:.1f}%"
        )
    
    st.divider()
    
    st.subheader("⚖️ Class Weights Applied")
    st.write("*Handles imbalanced data*")
    for sentiment, weight in class_weights.items():
        st.write(f"**{sentiment.capitalize()}:** {weight:.3f}")
    
    st.divider()
    
    st.subheader("📈 Model Performance")
    st.metric("Overall Accuracy", f"{acc*100:.2f}%")
    
    for sentiment in classes:
        if sentiment in report:
            precision = report[sentiment]['precision'] * 100
            recall = report[sentiment]['recall'] * 100
            f1 = report[sentiment]['f1-score'] * 100
            
            with st.expander(f"📌 {sentiment.capitalize()} Metrics"):
                st.write(f"**Precision:** {precision:.2f}%")
                st.write(f"**Recall:** {recall:.2f}%")
                st.write(f"**F1-Score:** {f1:.2f}%")

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    # Model status
    st.markdown(f"""
        <div class='success-box'>
            ✨ Model Ready with Balanced Training! | Accuracy: <strong>{acc*100:.2f}%</strong>
        </div>
    """, unsafe_allow_html=True)
    
    # Info box
    st.markdown("""
        <div class='info-box'>
            <strong>📌 How it works:</strong> This model uses <strong>class weighting</strong> to handle 
            imbalanced data, ensuring fair predictions across all sentiment classes. Enter any tweet, 
            review, or comment below for instant AI-powered sentiment analysis!
        </div>
    """, unsafe_allow_html=True)
    
    # User input
    user_input = st.text_area(
        "💬 Enter your text for analysis:", 
        height=150,
        placeholder="Type or paste a tweet, review, or comment here...",
        help="Enter any text you want to analyze for sentiment"
    )
    
    # Analyze button
    col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
    with col_btn2:
        analyze_button = st.button("🚀 Analyze Sentiment")
    
    # Analysis logic
    if analyze_button:
        if user_input.strip() == "":
            st.warning("⚠️ Please enter some text to analyze.")
        else:
            with st.spinner("🔍 Analyzing sentiment..."):
                cleaned_input = clean_text(user_input)
                input_vector = vectorizer.transform([cleaned_input])
                prediction = model.predict(input_vector)[0]
                probabilities = model.predict_proba(input_vector)[0]
                prob = probabilities.max() * 100
                
                # Get all class probabilities
                prob_dict = dict(zip(model.classes_, probabilities * 100))
                
                if prediction == "positive":
                    st.markdown(f"""
                        <div class='sentiment-card positive-card'>
                            <div class='sentiment-emoji'>😄</div>
                            <div class='sentiment-label'>Positive</div>
                            <div class='confidence-score'>Confidence: {prob:.2f}%</div>
                        </div>
                    """, unsafe_allow_html=True)
                    st.balloons()
                elif prediction == "negative":
                    st.markdown(f"""
                        <div class='sentiment-card negative-card'>
                            <div class='sentiment-emoji'>😠</div>
                            <div class='sentiment-label'>Negative</div>
                            <div class='confidence-score'>Confidence: {prob:.2f}%</div>
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                        <div class='sentiment-card neutral-card'>
                            <div class='sentiment-emoji'>😐</div>
                            <div class='sentiment-label'>Neutral</div>
                            <div class='confidence-score'>Confidence: {prob:.2f}%</div>
                        </div>
                    """, unsafe_allow_html=True)
                
                # Show probability breakdown
                st.subheader("📊 Confidence Breakdown")
                prob_df = pd.DataFrame({
                    'Sentiment': [s.capitalize() for s in prob_dict.keys()],
                    'Probability': list(prob_dict.values())
                })
                
                fig = px.bar(
                    prob_df, 
                    x='Sentiment', 
                    y='Probability',
                    color='Sentiment',
                    color_discrete_map={
                        'Positive': '#48bb78',
                        'Negative': '#f56565',
                        'Neutral': '#ed8936'
                    },
                    text='Probability'
                )
                fig.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
                fig.update_layout(
                    showlegend=False,
                    yaxis_title="Confidence (%)",
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)

with col2:
    # Class distribution visualization
    st.subheader("📊 Training Data Distribution")
    
    fig_dist = go.Figure(data=[go.Pie(
        labels=[s.capitalize() for s in class_dist.index],
        values=class_dist.values,
        hole=0.4,
        marker=dict(colors=['#48bb78', '#f56565', '#ed8936']),
        textinfo='label+percent',
        textfont=dict(size=14, color='white', family='Arial Black')
    )])
    
    fig_dist.update_layout(
        showlegend=True,
        height=350,
        margin=dict(t=20, b=20, l=20, r=20)
    )
    st.plotly_chart(fig_dist, use_container_width=True)
    
    # Confusion matrix
    st.subheader("🎯 Confusion Matrix")
    
    fig_cm = px.imshow(
        conf_matrix,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=[s.capitalize() for s in classes],
        y=[s.capitalize() for s in classes],
        color_continuous_scale='Purples',
        text_auto=True
    )
    fig_cm.update_layout(height=350)
    st.plotly_chart(fig_cm, use_container_width=True)

# Footer
st.markdown("""
    <div class='footer'>
        <strong>Built with ❤️ by Shlok Baraskar</strong><br>
        Powered by Streamlit, Scikit-learn, TF-IDF & Class Weighting for Imbalance Handling
    </div>
""", unsafe_allow_html=True)