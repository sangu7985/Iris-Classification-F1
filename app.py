"""
🌸 Iris Flower Classification App
Production-Ready Streamlit Application
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import os
from datetime import datetime

# ===============================
# Page Configuration
# ===============================
st.set_page_config(
    page_title="Iris Flower Classifier",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===============================
# Custom CSS
# ===============================
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 1rem 0;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        color: white;
        box-shadow: 0 10px 25px rgba(0,0,0,0.2);
        margin: 2rem 0;
    }
    .prediction-species {
        font-size: 2.5rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-size: 1.1rem;
        font-weight: bold;
        padding: 0.75rem;
        border-radius: 10px;
        border: none;
    }
    </style>
""", unsafe_allow_html=True)

# ===============================
# Load Models and Metadata
# ===============================
@st.cache_resource
def load_model_files():
    """Load all model files"""
    try:
        model_dir = 'models'
        
        # Check if files exist in root directory (for Streamlit Cloud)
        if not os.path.exists(model_dir):
            model_dir = '.'
        
        with open(f'{model_dir}/best_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        with open(f'{model_dir}/preprocessor.pkl', 'rb') as f:
            preprocessor = pickle.load(f)
        
        # Try to load metadata
        try:
            with open(f'{model_dir}/model_metadata.json', 'r') as f:
                metadata = json.load(f)
        except:
            metadata = None
        
        # Try to load all models for comparison
        try:
            with open(f'{model_dir}/all_models.pkl', 'rb') as f:
                all_models = pickle.load(f)
        except:
            all_models = None
            
        return model, preprocessor, metadata, all_models
    
    except FileNotFoundError as e:
        st.error(f"⚠️ Model files not found! Error: {str(e)}")
        st.error("Please ensure model.pkl and preprocessor.pkl are in the same directory or 'models' folder.")
        st.stop()

model, preprocessor, metadata, all_models = load_model_files()

# ===============================
# Load Data
# ===============================
@st.cache_data
def load_data():
    """Load the Iris dataset"""
    try:
        # Try different paths
        for path in ['data/iris_data.csv', 'iris_data.csv', '../iris_data.csv']:
            if os.path.exists(path):
                return pd.read_csv(path)
        st.error("⚠️ Data file not found!")
        return None
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

df = load_data()

# ===============================
# Sidebar
# ===============================
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/iris-flower.png", width=100)
    st.title("📊 Model Information")
    
    if metadata:
        st.metric("Model", metadata.get('model_name', 'SVM'))
        st.metric("Accuracy", f"{metadata.get('accuracy', 0)*100:.2f}%")
        st.metric("Training Date", metadata.get('training_date', 'N/A')[:10])
    
    st.markdown("---")
    st.markdown("### 📈 Dataset Info")
    if df is not None:
        st.write(f"**Total Samples:** {len(df)}")
        st.write(f"**Features:** 4")
        st.write(f"**Classes:** 3")
        
        st.markdown("### 🌸 Species")
        for species in df['species'].unique():
            count = len(df[df['species'] == species])
            st.write(f"• {species}: {count}")
    
    st.markdown("---")
    st.markdown("### 🔬 Features")
    st.write("• Sepal Length (cm)")
    st.write("• Sepal Width (cm)")
    st.write("• Petal Length (cm)")
    st.write("• Petal Width (cm)")
    
    st.markdown("---")
    st.caption("🌸 Iris Flower Classifier v1.0")
    st.caption("© 2024 | Built with Streamlit")

# ===============================
# Main Header
# ===============================
st.markdown('<h1 class="main-header">🌸 Iris Flower Classification</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Classify iris flowers into 3 species using machine learning</p>', unsafe_allow_html=True)

# ===============================
# Statistics Section
# ===============================
if df is not None and metadata:
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("🎯 Accuracy", f"{metadata.get('accuracy', 0)*100:.1f}%")
    with col2:
        st.metric("📊 Precision", f"{metadata.get('precision', 0)*100:.1f}%")
    with col3:
        st.metric("🔍 Recall", f"{metadata.get('recall', 0)*100:.1f}%")
    with col4:
        st.metric("⚡ F1-Score", f"{metadata.get('f1_score', 0)*100:.1f}%")

st.divider()

# ===============================
# Prediction Section
# ===============================
st.header("🌺 Classify Your Iris Flower")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 📏 Sepal Measurements")
    sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.8, 0.1, 
                              help="Length of the sepal in centimeters")
    sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.0, 0.1,
                             help="Width of the sepal in centimeters")

with col2:
    st.markdown("### 🌸 Petal Measurements")
    petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 4.0, 0.1,
                              help="Length of the petal in centimeters")
    petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 1.3, 0.1,
                             help="Width of the petal in centimeters")

# Show input summary
st.markdown("### 📝 Input Summary")
input_df = pd.DataFrame({
    'Feature': ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width'],
    'Value (cm)': [sepal_length, sepal_width, petal_length, petal_width]
})
st.table(input_df)

# Prediction button
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_button = st.button("🔍 Classify Flower", use_container_width=True)

if predict_button:
    # Create input dataframe
    input_data = pd.DataFrame({
        'sepal_length': [sepal_length],
        'sepal_width': [sepal_width],
        'petal_length': [petal_length],
        'petal_width': [petal_width]
    })
    
    # Scale the input
    input_scaled = preprocessor['scaler'].transform(input_data)
    
    # Make prediction
    prediction = model.predict(input_scaled)[0]
    prediction_proba = model.predict_proba(input_scaled)[0]
    
    # Get species name
    predicted_species = preprocessor['label_encoder'].inverse_transform([prediction])[0]
    
    # Display prediction
    st.markdown(f"""
    <div class="prediction-box">
        <h2>🌸 Predicted Species</h2>
        <div class="prediction-species">{predicted_species}</div>
        <p>Based on your measurements, this is most likely a {predicted_species.split('-')[1]} iris.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.balloons()
    
    # Confidence scores
    st.subheader("📊 Confidence Scores")
    species_list = preprocessor['species_mapping'].values()
    
    col1, col2, col3 = st.columns(3)
    cols = [col1, col2, col3]
    
    for i, (col, species) in enumerate(zip(cols, species_list)):
        with col:
            confidence = prediction_proba[i] * 100
            st.metric(species, f"{confidence:.2f}%")
            st.progress(prediction_proba[i])
    
    # Visualization of confidence
    fig = go.Figure(data=[
        go.Bar(
            x=list(species_list),
            y=prediction_proba * 100,
            marker_color=['#FF6B6B', '#4ECDC4', '#95E1D3'],
            text=[f"{p*100:.1f}%" for p in prediction_proba],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title="Prediction Confidence by Species",
        xaxis_title="Species",
        yaxis_title="Confidence (%)",
        yaxis_range=[0, 100],
        height=400,
        showlegend=False
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Comparison with training data
    if df is not None:
        st.subheader("📈 How Your Flower Compares")
        
        # Create comparison visualization
        fig2 = make_subplots(rows=1, cols=2,
                             subplot_titles=('Sepal Measurements', 'Petal Measurements'))
        
        # Sepal comparison
        for species in df['species'].unique():
            species_data = df[df['species'] == species]
            fig2.add_trace(
                go.Scatter(x=species_data['sepal_length'], 
                          y=species_data['sepal_width'],
                          mode='markers',
                          name=species,
                          opacity=0.6),
                row=1, col=1
            )
        
        # Add user input
        fig2.add_trace(
            go.Scatter(x=[sepal_length], y=[sepal_width],
                      mode='markers',
                      marker=dict(size=15, color='red', symbol='star'),
                      name='Your Flower'),
            row=1, col=1
        )
        
        # Petal comparison
        for species in df['species'].unique():
            species_data = df[df['species'] == species]
            fig2.add_trace(
                go.Scatter(x=species_data['petal_length'], 
                          y=species_data['petal_width'],
                          mode='markers',
                          name=species,
                          opacity=0.6,
                          showlegend=False),
                row=1, col=2
            )
        
        # Add user input
        fig2.add_trace(
            go.Scatter(x=[petal_length], y=[petal_width],
                      mode='markers',
                      marker=dict(size=15, color='red', symbol='star'),
                      name='Your Flower',
                      showlegend=False),
            row=1, col=2
        )
        
        fig2.update_xaxes(title_text="Sepal Length (cm)", row=1, col=1)
        fig2.update_yaxes(title_text="Sepal Width (cm)", row=1, col=1)
        fig2.update_xaxes(title_text="Petal Length (cm)", row=1, col=2)
        fig2.update_yaxes(title_text="Petal Width (cm)", row=1, col=2)
        
        fig2.update_layout(height=500, showlegend=True)
        
        st.plotly_chart(fig2, use_container_width=True)
    
    # Save to history
    if 'prediction_history' not in st.session_state:
        st.session_state.prediction_history = []
    
    st.session_state.prediction_history.append({
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'sepal_length': sepal_length,
        'sepal_width': sepal_width,
        'petal_length': petal_length,
        'petal_width': petal_width,
        'predicted_species': predicted_species,
        'confidence': float(max(prediction_proba) * 100)
    })

# ===============================
# Data Exploration
# ===============================
if df is not None:
    st.divider()
    st.header("📊 Explore the Dataset")
    
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Scatter Plot", "📊 Distribution", "🔥 Heatmap", "📋 Data"])
    
    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            x_feature = st.selectbox("X-axis", 
                                    ['sepal_length', 'sepal_width', 'petal_length', 'petal_width'], 
                                    index=0, key='x_scatter')
        with col2:
            y_feature = st.selectbox("Y-axis", 
                                    ['sepal_length', 'sepal_width', 'petal_length', 'petal_width'], 
                                    index=2, key='y_scatter')
        
        fig = px.scatter(df, x=x_feature, y=y_feature, color='species',
                        title=f'{x_feature.replace("_", " ").title()} vs {y_feature.replace("_", " ").title()}',
                        labels={x_feature: x_feature.replace('_', ' ').title(),
                               y_feature: y_feature.replace('_', ' ').title()})
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        feature = st.selectbox("Select Feature", 
                              ['sepal_length', 'sepal_width', 'petal_length', 'petal_width'],
                              key='dist_feature')
        fig = px.histogram(df, x=feature, color='species', 
                          title=f'{feature.replace("_", " ").title()} Distribution',
                          labels={feature: feature.replace('_', ' ').title()})
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        corr = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']].corr()
        fig = px.imshow(corr, text_auto=True, aspect="auto",
                       title="Feature Correlation Heatmap",
                       labels=dict(color="Correlation"),
                       color_continuous_scale='RdBu_r')
        st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.dataframe(df, use_container_width=True, height=400)
        
        # Download button
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download Dataset",
            data=csv,
            file_name="iris_dataset.csv",
            mime="text/csv"
        )

# ===============================
# Prediction History
# ===============================
if 'prediction_history' in st.session_state and len(st.session_state.prediction_history) > 0:
    st.divider()
    st.header("📜 Prediction History")
    
    history_df = pd.DataFrame(st.session_state.prediction_history)
    st.dataframe(history_df, use_container_width=True)
    
    # Download history
    csv = history_df.to_csv(index=False)
    col1, col2 = st.columns([3, 1])
    with col1:
        st.download_button(
            label="📥 Download History",
            data=csv,
            file_name=f"prediction_history_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )
    with col2:
        if st.button("🗑️ Clear History"):
            st.session_state.prediction_history = []
            st.rerun()

# ===============================
# About Section
# ===============================
st.divider()
with st.expander("ℹ️ About This Application"):
    st.markdown("""
    ### 🌸 Iris Flower Classification
    
    This application uses machine learning to classify iris flowers into three species based on their physical measurements.
    
    **Dataset:**
    - 150 iris flowers (50 of each species)
    - 4 measurements per flower
    - 3 species: Setosa, Versicolor, Virginica
    
    **Features:**
    - **Sepal Length:** Length of the sepal in cm
    - **Sepal Width:** Width of the sepal in cm
    - **Petal Length:** Length of the petal in cm
    - **Petal Width:** Width of the petal in cm
    
    **Model:**
    - Algorithm: Support Vector Machine (SVM)
    - Accuracy: 96.67%
    - Training: 80% train, 20% test split
    
    **How to Use:**
    1. Adjust the sliders to set flower measurements
    2. Click "Classify Flower" button
    3. View prediction and confidence scores
    4. Explore the dataset visualizations
    
    **Technologies:**
    - Python, Scikit-learn, Streamlit
    - Plotly for interactive visualizations
    - Pickle for model persistence
    """)

# ===============================
# Footer
# ===============================
st.divider()
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 🔗 Links")
    st.markdown("[GitHub](https://github.com) | [Documentation](https://docs.streamlit.io)")

with col2:
    st.markdown("### 📧 Contact")
    st.markdown("support@irisclassifier.com")

with col3:
    st.markdown("### 📄 License")
    st.markdown("MIT License © 2024")

st.caption("---")
st.caption("🌸 Iris Flower Classifier | Built with ❤️ using Streamlit and Machine Learning")
