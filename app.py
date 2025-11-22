#!/usr/bin/env python
# coding: utf-8

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Configuración de la página
st.set_page_config(
    page_title="Clasificación de especies IRIS",
    page_icon="🌸",
    layout="wide"
)

# Título principal
st.title("Clasificación de Especies IRIS")
st.markdown("---")

# Cargar datos
@st.cache_data
def load_data():
    iris = datasets.load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    return df, iris

df, iris = load_data()

# ===========================================
# SECCIÓN: PARÁMETROS DE ENTRADA
# ===========================================
st.header("Parámetros de Entrada")

st.sidebar.header("Configuración")
st.sidebar.markdown("Ingrese las medidas de la flor:")

def user_input_features():
    st.sidebar.subheader("Medidas de la Flor")
    
    st.sidebar.markdown("**Dimensiones del Sépalo:**")
    sepal_length = st.sidebar.slider('Largo del sépalo (cm)', 4.0, 8.0, 5.8)
    sepal_width = st.sidebar.slider('Ancho del sépalo (cm)', 2.0, 4.5, 3.0)
    
    st.sidebar.markdown("**Dimensiones del Pétalo:**")
    petal_length = st.sidebar.slider('Largo del pétalo (cm)', 1.0, 7.0, 4.0)
    petal_width = st.sidebar.slider('Ancho del pétalo (cm)', 0.1, 2.5, 1.2)
    
    data = {
        'sepal length (cm)': sepal_length,
        'sepal width (cm)': sepal_width,
        'petal length (cm)': petal_length,
        'petal width (cm)': petal_width
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

# Mostrar parámetros de entrada en columnas organizadas
st.subheader("Valores Ingresados")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="Largo Sépalo", 
        value=f"{input_df['sepal length (cm)'].values[0]:.1f} cm"
    )

with col2:
    st.metric(
        label="Ancho Sépalo", 
        value=f"{input_df['sepal width (cm)'].values[0]:.1f} cm"
    )

with col3:
    st.metric(
        label="Largo Pétalo", 
        value=f"{input_df['petal length (cm)'].values[0]:.1f} cm"
    )

with col4:
    st.metric(
        label="Ancho Pétalo", 
        value=f"{input_df['petal width (cm)'].values[0]:.1f} cm"
    )

st.markdown("---")

# ===========================================
# SECCIÓN: MODELO Y PREDICCIÓN
# ===========================================
st.header("Modelo de Clasificación")

# División de datos y modelo
X = df.drop('species', axis=1)
y = df['species']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Entrenar modelo
@st.cache_resource
def train_model():
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

model = train_model()

# Predicciones
predictions = model.predict(X_test)
prediction_proba = model.predict_proba(input_df)

# Métricas del modelo
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, average='weighted')
recall = recall_score(y_test, predictions, average='weighted')
f1 = f1_score(y_test, predictions, average='weighted')

# Mostrar métricas
st.subheader("Métricas del Modelo")
st.write("Rendimiento del modelo en el conjunto de prueba:")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Accuracy", f"{accuracy:.4f}", help="Porcentaje de predicciones correctas")

with col2:
    st.metric("Precision", f"{precision:.4f}", help="Exactitud de las predicciones positivas")

with col3:
    st.metric("Recall", f"{recall:.4f}", help="Capacidad de detectar casos positivos")

with col4:
    st.metric("F1-Score", f"{f1:.4f}", help="Media armónica entre Precision y Recall")

st.markdown("---")

# ===========================================
# SECCIÓN: RESULTADO DE PREDICCIÓN
# ===========================================
st.header("Resultado de Predicción")

# Predicción para el usuario
prediction = model.predict(input_df)[0]
probability = np.max(prediction_proba)

# Crear un contenedor destacado para la predicción
prediction_container = st.container()
with prediction_container:
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Especie Identificada")
        # Mostrar con colores según la confianza
        if probability > 0.8:
            st.success(f"# {prediction.upper()}")
        elif probability > 0.6:
            st.warning(f"# {prediction.upper()}")
        else:
            st.error(f"# {prediction.upper()}")
    
    with col2:
        st.subheader("Nivel de Confianza")
        # Barra de progreso para la confianza
        st.progress(float(probability))
        st.metric("Probabilidad", f"{probability:.2%}")

# Mostrar probabilidades por especie
st.subheader("Distribución de Probabilidades")
prob_df = pd.DataFrame({
    'Especie': ['setosa', 'versicolor', 'virginica'],
    'Probabilidad': prediction_proba[0]
})

fig_probs = px.bar(
    prob_df, 
    x='Especie', 
    y='Probabilidad',
    color='Probabilidad',
    color_continuous_scale='Viridis',
    title='Probabilidad por Especie'
)
st.plotly_chart(fig_probs, width='stretch')

st.markdown("---")

# ===========================================
# SECCIÓN: VISUALIZACIONES
# ===========================================
st.header("Visualizaciones")

# Gráfica 3D interactiva
st.subheader("Visualización 3D Interactiva")

# Preparar datos para el gráfico 3D
fig_3d = px.scatter_3d(
    df, 
    x='sepal length (cm)', 
    y='sepal width (cm)', 
    z='petal length (cm)',
    color='species',
    title='Distribución de Especies en el Espacio 3D',
    labels={'species': 'Especie'},
    opacity=0.7
)

# Añadir el punto nuevo del usuario
fig_3d.add_trace(go.Scatter3d(
    x=[input_df['sepal length (cm)'].values[0]],
    y=[input_df['sepal width (cm)'].values[0]],
    z=[input_df['petal length (cm)'].values[0]],
    mode='markers',
    marker=dict(
        size=12,
        color='red',
        symbol='diamond',
        line=dict(width=2, color='darkred')
    ),
    name='Muestra Nueva'
))

st.plotly_chart(fig_3d, width='stretch')

# Visualizaciones adicionales
st.subheader("Análisis Exploratorio")

# Tabs para organizar las visualizaciones
tab1, tab2, tab3, tab4 = st.tabs([
    "Histogramas", 
    "Matriz Correlación", 
    "Scatter Matrix", 
    "Boxplots"
])

with tab1:
    st.subheader("Distribución por Característica")
    
    feature_select = st.selectbox(
        "Seleccione la característica para analizar:",
        ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
    )
    
    fig_hist = px.histogram(
        df, 
        x=feature_select, 
        color='species',
        marginal='box',
        title=f'Distribución de {feature_select} por Especie',
        barmode='overlay'
    )
    st.plotly_chart(fig_hist, width='stretch')

with tab2:
    st.subheader("Matriz de Correlación")
    
    # Calcular matriz de correlación
    corr_matrix = df.drop('species', axis=1).corr()
    
    fig_corr = px.imshow(
        corr_matrix,
        text_auto=True,
        aspect='auto',
        title='Relación entre Características de las Flores',
        color_continuous_scale='RdBu_r'
    )
    st.plotly_chart(fig_corr, width='stretch')

with tab3:
    st.subheader("Análisis Multivariable")
    st.write("Relaciones entre todas las características:")
    
    fig_scatter = px.scatter_matrix(
        df,
        dimensions=df.columns[:-1],
        color='species',
        title='Matriz de Dispersión - Todas las Características',
        height=700
    )
    st.plotly_chart(fig_scatter, width='stretch')

with tab4:
    st.subheader("Distribución por Especie")
    
    feature_box = st.selectbox(
        "Seleccione la característica:",
        ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)'],
        key='boxplot_select'
    )
    
    fig_box = px.box(
        df, 
        x='species', 
        y=feature_box,
        color='species',
        title=f'Distribución de {feature_box} por Especie'
    )
    st.plotly_chart(fig_box, width='stretch')

st.markdown("---")

# ===========================================
# SECCIÓN: INFORMACIÓN DEL DATASET
# ===========================================
st.header("Información del Dataset")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Muestra de Datos")
    st.dataframe(df.head(10), width='stretch')

with col2:
    st.subheader("Estadísticas Descriptivas")
    st.dataframe(df.describe(), width='stretch')

# ===========================================
# SECCIÓN: INFORMACIÓN DEL EQUIPO
# ===========================================
st.markdown("---")
st.header("Integrantes del Equipo")

team_col1, team_col2, team_col3 = st.columns(3)

with team_col1:
    st.subheader("Juan Diego Torregroza")

with team_col2:
    st.subheader("Juan Acosta")

with team_col3:
    st.subheader("Génesis Barrios")

# ===========================================
# SECCIÓN: INFORMACIÓN TÉCNICA
# ===========================================
with st.expander("Información Técnica del Modelo"):
    st.markdown("""
    **Modelo Utilizado:** Random Forest Classifier
    
    **Configuración:**
    - Número de árboles: 100
    - Semilla aleatoria: 42
    - División de datos: 70% entrenamiento, 30% prueba
    
    **Características del Dataset IRIS:**
    - Muestras totales: 150
    - Especies: setosa, versicolor, virginica
    - Características por muestra: 4
    - Dataset balanceado (50 muestras por especie)
    """)

# Footer
st.markdown("---")
st.markdown("**Clasificación de Especies IRIS** - Proyecto de Minería de Datos")