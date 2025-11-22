# 📊 Clasificación de Especies IRIS - Dashboard Interactivo

Este repositorio contiene una **aplicación web interactiva** construida con Streamlit para **clasificar especies de flores iris** usando Machine Learning.  
La aplicación fue desarrollada con fines educativos para proyectos de **Minería de Datos** y **Aprendizaje Automático**.

---

## 🎯 Propósito

Esta aplicación demuestra:
- **Clasificación en tiempo real** de flores iris usando el algoritmo Random Forest
- **Visualización interactiva** del dataset iris en 2D y 3D
- **Métricas de rendimiento del modelo** (Accuracy, Precision, Recall, F1-Score)
- **Análisis Exploratorio de Datos (EDA)** con gráficos interactivos
- **Interfaz amigable** para usuarios no técnicos que exploran conceptos de ML

El objetivo principal es proporcionar una herramienta educativa que permita a los usuarios comprender cómo funciona la clasificación con aprendizaje automático ajustando las medidas de las flores y viendo predicciones en tiempo real.

---

## 🚀 Cómo Usar

### Prerrequisitos
Asegúrate de tener Python 3.8+ instalado en tu sistema.

### Instalación

1. **Clona este repositorio:**
```bash
git clone https://github.com/jadevx/streamlit_iris.git
cd streamlit_iris
```

2. **Instala las dependencias necesarias:**
```bash
pip install streamlit pandas numpy matplotlib seaborn scikit-learn plotly
```

### Ejecución

3. **Ejecuta la aplicación:**
```bash
streamlit run app.py
```

4. **Abre tu navegador:**
La aplicación se abrirá automáticamente en `http://localhost:8501`

---

## 📱 Guía de Uso de la Aplicación

### 1️⃣ Ajustar Parámetros
En la **barra lateral izquierda**, encontrarás controles deslizantes para ajustar:
- **Largo del sépalo** (4.0 - 8.0 cm)
- **Ancho del sépalo** (2.0 - 4.5 cm)
- **Largo del pétalo** (1.0 - 7.0 cm)
- **Ancho del pétalo** (0.1 - 2.5 cm)

### 2️⃣ Ver la Predicción
La aplicación mostrará:
- **Especie identificada** (setosa, versicolor o virginica)
- **Nivel de confianza** de la predicción
- **Probabilidades** para cada especie

### 3️⃣ Explorar Visualizaciones
Navega por las diferentes pestañas para ver:
- **Gráfico 3D interactivo** con tu muestra resaltada
- **Histogramas** de distribución por característica
- **Matriz de correlación** entre variables
- **Scatter matrix** con todas las relaciones
- **Boxplots** para comparar especies

### 4️⃣ Analizar el Modelo
Revisa las métricas de rendimiento del modelo:
- **Accuracy**: Porcentaje de predicciones correctas
- **Precision**: Exactitud de las predicciones positivas
- **Recall**: Capacidad de detectar casos positivos
- **F1-Score**: Media armónica entre Precision y Recall

---

## 📂 Estructura del Proyecto

```
iris-classification-app/
│
├── app.py                 # Aplicación principal de Streamlit
├── README.md              # Este archivo
└── requirements.txt       # Dependencias (opcional)
```

---

## 📊 Dataset: Iris

### Descripción General
- **Nombre del dataset:** Iris (clásico de scikit-learn)
- **Número de muestras:** 150
- **Número de características:** 4
- **Número de clases:** 3 (setosa, versicolor, virginica)
- **Distribución:** Balanceado (50 muestras por especie)

### Variables

| Variable | Tipo | Rango | Descripción |
|----------|------|-------|-------------|
| **sepal length** | `float` | 4.3 - 7.9 cm | Largo del sépalo |
| **sepal width** | `float` | 2.0 - 4.4 cm | Ancho del sépalo |
| **petal length** | `float` | 1.0 - 6.9 cm | Largo del pétalo |
| **petal width** | `float` | 0.1 - 2.5 cm | Ancho del pétalo |
| **species** | `categorical` | {setosa, versicolor, virginica} | **Variable objetivo**: Especie de la flor |

---

## 🤖 Modelo de Machine Learning

### Algoritmo Utilizado
**Random Forest Classifier**

### Configuración del Modelo
- **Número de árboles:** 100
- **Semilla aleatoria:** 42
- **División de datos:** 70% entrenamiento, 30% prueba
- **Métricas de evaluación:** Accuracy, Precision, Recall, F1-Score

### Rendimiento Esperado
El modelo Random Forest generalmente alcanza una precisión superior al 95% en el dataset Iris debido a la clara separabilidad de las clases.

---

## 🎨 Características de la Aplicación

### Visualizaciones Interactivas
- ✅ Gráfico 3D rotatorio con puntos por especie
- ✅ Histogramas con distribuciones superpuestas
- ✅ Matriz de correlación con mapa de calor
- ✅ Scatter matrix multivariable
- ✅ Boxplots comparativos por especie

### Funcionalidades
- ✅ Predicción en tiempo real
- ✅ Cálculo de probabilidades
- ✅ Métricas del modelo
- ✅ Análisis exploratorio completo
- ✅ Interfaz responsiva y moderna

---

## 💡 Casos de Uso Educativo

Esta aplicación es ideal para:
- 📚 Enseñanza de conceptos de Machine Learning
- 🎓 Proyectos universitarios de Minería de Datos
- 👨‍💻 Práctica con clasificación supervisada
- 📊 Demostración de visualización de datos
- 🔬 Experimentos con parámetros de modelos

---

## 🛠️ Tecnologías Utilizadas

- **Streamlit:** Framework para aplicaciones web interactivas
- **Pandas:** Manipulación y análisis de datos
- **NumPy:** Computación numérica
- **Scikit-learn:** Algoritmos de Machine Learning
- **Plotly:** Visualizaciones interactivas
- **Matplotlib/Seaborn:** Gráficos estadísticos

---

## 📝 Notas Técnicas

- El modelo se entrena automáticamente al cargar la aplicación
- Los datos se almacenan en caché para mejor rendimiento
- Las visualizaciones son completamente interactivas (zoom, rotación, hover)
- La aplicación es responsiva y se adapta a diferentes tamaños de pantalla

---

## 🔮 Mejoras Futuras

- [ ] Agregar más algoritmos de clasificación
- [ ] Comparación de modelos en tiempo real
- [ ] Exportación de predicciones
- [ ] Carga de datasets personalizados
- [ ] Ajuste de hiperparámetros desde la interfaz

---

## ✍️ Autores

- **Juan Diego Torregroza**
- **Juan Acosta Venegas**
- **Génesis Barrios**

🏫 **Universidad de la Costa** – Minería de Datos  
📅 Noviembre 2025

---

## 📄 Licencia

Este proyecto fue creado con fines educativos. Libre uso para aprendizaje y enseñanza.

---

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Para cambios importantes:
1. Haz fork del proyecto
2. Crea una rama para tu característica (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

---

## 📧 Contacto

Para preguntas o sugerencias sobre este proyecto, por favor contacta a los autores a través de la Universidad de la Costa.

---

**🌸 ¡Disfruta explorando la clasificación de flores Iris con Machine Learning! 🌸**