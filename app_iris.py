import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Iris Flower Classifier", page_icon="🌸", layout="wide")

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('iris_data.csv')
    return df

# Train model
@st.cache_resource
def train_model(df, model_name):
    X = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]
    y = df['species']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    if model_name == "Logistic Regression":
        model = LogisticRegression(max_iter=200)
    elif model_name == "K-Nearest Neighbors":
        model = KNeighborsClassifier(n_neighbors=5)
    else:  # Decision Tree
        model = DecisionTreeClassifier(random_state=42)
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    cm = confusion_matrix(y_test, y_pred)
    
    metrics = {'accuracy': accuracy, 'precision': precision, 'recall': recall}
    
    return model, metrics, cm, X.columns

# Main app
st.title("🌸 Iris Flower Classifier")
st.markdown("Classify iris flowers into 3 species using machine learning")
st.markdown("---")

df = load_data()

# Sidebar
with st.sidebar:
    st.header("📊 Dataset Info")
    st.write(f"Total Flowers: {len(df)}")
    st.write(f"Features: 4")
    st.write(f"Species: 3")
    
    st.markdown("---")
    st.markdown("### Species")
    for species in df['species'].unique():
        count = len(df[df['species'] == species])
        st.write(f"• {species}: {count}")
    
    st.markdown("---")
    st.markdown("### Features")
    st.write("• Sepal Length (cm)")
    st.write("• Sepal Width (cm)")
    st.write("• Petal Length (cm)")
    st.write("• Petal Width (cm)")

# Model selection
st.header("⚙️ Choose Model")
col1, col2, col3 = st.columns(3)

with col1:
    if st.button("📊 Logistic Regression", width='stretch'):
        st.session_state['model_name'] = "Logistic Regression"

with col2:
    if st.button("🎯 K-Nearest Neighbors", width='stretch'):
        st.session_state['model_name'] = "K-Nearest Neighbors"

with col3:
    if st.button("🌳 Decision Tree", width='stretch'):
        st.session_state['model_name'] = "Decision Tree"

# Train button
if 'model_name' in st.session_state:
    st.info(f"Selected: {st.session_state['model_name']}")
    
    if st.button("🚀 Train Model", type="primary"):
        with st.spinner("Training..."):
            model, metrics, cm, features = train_model(df, st.session_state['model_name'])
            st.session_state['model'] = model
            st.session_state['metrics'] = metrics
            st.session_state['cm'] = cm
            st.session_state['features'] = features
            st.session_state['trained'] = True
            st.success("Model trained!")

st.markdown("---")

# Show metrics
if 'metrics' in st.session_state:
    st.header("📈 Model Performance")
    
    col1, col2, col3, col4 = st.columns(4)
    
    m = st.session_state['metrics']
    
    with col1:
        st.metric("Accuracy", f"{m['accuracy']:.1%}")
    with col2:
        st.metric("Precision", f"{m['precision']:.1%}")
    with col3:
        st.metric("Recall", f"{m['recall']:.1%}")
    with col4:
        st.metric("Model", st.session_state['model_name'].split()[0])
    
    # Confusion matrix
    st.subheader("Confusion Matrix")
    species_names = df['species'].unique()
    
    fig = go.Figure(data=go.Heatmap(
        z=st.session_state['cm'],
        x=species_names,
        y=species_names,
        colorscale='Blues',
        text=st.session_state['cm'],
        texttemplate='%{text}',
        textfont={"size": 16}
    ))
    fig.update_layout(
        xaxis_title="Predicted",
        yaxis_title="Actual",
        width=500,
        height=400
    )
    st.plotly_chart(fig)
    
    st.markdown("---")

# Prediction
st.header("🌺 Predict Iris Species")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.8, 0.1)
    sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.0, 0.1)

with col2:
    petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 4.0, 0.1)
    petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 1.3, 0.1)

if st.button("🔍 Classify Flower", type="secondary"):
    if 'trained' not in st.session_state:
        st.warning("Train a model first!")
    else:
        input_data = pd.DataFrame({
            'sepal_length': [sepal_length],
            'sepal_width': [sepal_width],
            'petal_length': [petal_length],
            'petal_width': [petal_width]
        })
        
        prediction = st.session_state['model'].predict(input_data)[0]
        proba = st.session_state['model'].predict_proba(input_data)[0]
        
        st.markdown("---")
        st.success(f"## Predicted Species: {prediction}")
        
        # Show probabilities
        st.subheader("Confidence Scores")
        species_list = df['species'].unique()
        for i, species in enumerate(species_list):
            st.progress(proba[i], text=f"{species}: {proba[i]*100:.1f}%")

# Data exploration
st.markdown("---")
st.header("📊 Data Exploration")

tab1, tab2, tab3 = st.tabs(["Scatter Plot", "Distribution", "Data Sample"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        x_feature = st.selectbox("X-axis", ['sepal_length', 'sepal_width', 'petal_length', 'petal_width'], index=0)
    with col2:
        y_feature = st.selectbox("Y-axis", ['sepal_length', 'sepal_width', 'petal_length', 'petal_width'], index=2)
    
    fig = px.scatter(df, x=x_feature, y=y_feature, color='species',
                    title=f'{x_feature} vs {y_feature}')
    st.plotly_chart(fig, width='stretch')

with tab2:
    feature = st.selectbox("Select Feature", ['sepal_length', 'sepal_width', 'petal_length', 'petal_width'])
    fig = px.histogram(df, x=feature, color='species', title=f'{feature} Distribution')
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.dataframe(df, width='stretch')

# Info
st.markdown("---")
with st.expander("ℹ️ About Iris Classification"):
    st.markdown("""
    **Dataset:**
    - 150 iris flowers (50 of each species)
    - 4 measurements per flower
    - 3 species: Setosa, Versicolor, Virginica
    
    **How it works:**
    1. Load 150 flower measurements
    2. Split: 80% train, 20% test
    3. Train classification model
    4. Predict species for new flowers
    
    **Models:**
    - Logistic Regression: Fast and simple
    - K-Nearest Neighbors: Checks 5 closest flowers
    - Decision Tree: Makes decision rules
    
    **Metrics:**
    - Accuracy: % of correct predictions
    - Precision: Correct predictions per class
    - Recall: How many of each class found
    """)
