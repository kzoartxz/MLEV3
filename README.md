# Heart-ML: Análisis Integral de Salud Cardiovascular

## 1. Descripción General del Proyecto

**Heart-ML** es un proyecto integral de ciencia de datos enfocado en el análisis de la salud cardiovascular a través de un conjunto de datos sobre hábitos de tabaquismo y consumo de alcohol. El objetivo es aplicar diversas técnicas de machine learning para extraer insights valiosos, predecir condiciones de salud y segmentar a los pacientes en grupos con características homogéneas.

El proyecto abarca tres áreas principales del aprendizaje automático:
- **Regresión:** Para predecir valores numéricos continuos relacionados con la salud.
- **Clasificación:** Para predecir categorías o diagnósticos, como la presencia o ausencia de una condición.
- **Clustering:** Para identificar agrupaciones naturales en los datos y definir perfiles de pacientes sin información previamente etiquetada.

## 2. Metodología

El proyecto sigue un flujo de trabajo estructurado inspirado en la metodología **CRISP-DM (Cross-Industry Standard Process for Data Mining)**, que se desglosa en las siguientes fases:
1.  **Comprensión del Negocio y los Datos:** Análisis exploratorio para entender las variables y sus relaciones.
2.  **Preparación de los Datos:** Limpieza, manejo de valores nulos, transformación y creación de nuevas características (feature engineering).
3.  **Modelado:** Aplicación de algoritmos de regresión, clasificación y clustering.
4.  **Evaluación:** Medición del rendimiento de los modelos y la calidad de los clusters.
5.  **Despliegue:** Orquestación de los pipelines de machine learning con Apache Airflow para su ejecución automática y programada.

## 3. Estructura del Proyecto

El repositorio está organizado utilizando una estructura de proyecto Kedro, que promueve la reproducibilidad y la modularidad.

```
/
├── airflow/                    # Configuración y DAGs de Apache Airflow
│   ├── dags/                   # Definiciones de los pipelines de Airflow
│   └── ...
├── data/                       # Datos brutos, intermedios, modelos y reportes
│   ├── 01_raw/                 # Dataset original (smoking_driking_dataset_Ver01.csv)
│   ├── 02_intermediate/        # Datos procesados y listos para modelado
│   ├── 06_models/              # Modelos serializados (scaler, umap, hdbscan)
│   └── 08_reporting/           # Resultados, métricas y visualizaciones
├── heart-ml/                   # Directorio principal del proyecto Kedro
│   ├── conf/                   # Ficheros de configuración de Kedro
│   ├── notebooks/              # Jupyter Notebooks para análisis exploratorio y modelado
│   ├── scripts/                # Scripts de Python para la lógica de los pipelines
│   └── src/                    # Código fuente del proyecto Kedro
├── README.md                   # Esta documentación
└── ...
```

## 4. Análisis de Datos y Modelado

### 4.1. Conjunto de Datos

**Dataset Principal:**
-   **Nombre:** `smoking_driking_dataset_Ver01.csv`
-   **Ubicación:** `data/01_raw/`
-   **Tamaño Original:** ~109 MB (~991,346 registros)
-   **Descripción:** Conjunto de datos sobre salud cardiovascular que contiene información demográfica, médica y de estilo de vida de pacientes.

**Variables Demográficas:**
-   `age`: Edad del paciente
-   `sex`: Sexo (Male/Female)
-   `height`: Altura en centímetros
-   `weight`: Peso en kilogramos

**Variables Clínicas:**
-   `SBP`, `DBP`: Presión arterial sistólica y diastólica
-   `tot_chole`: Colesterol total
-   `HDL_chole`, `LDL_chole`: Colesterol HDL y LDL
-   `triglyceride`: Triglicéridos
-   `BLDS`: Glucosa en sangre
-   `SGOT_AST`, `SGOT_ALT`: Enzimas hepáticas
-   `gamma_GTP`: Gamma-glutamil transferasa
-   `hemoglobin`: Hemoglobina
-   `serum_creatinine`: Creatinina sérica
-   `urine_protein`: Proteína en orina
-   `waistline`: Circunferencia de cintura

**Variables de Estilo de Vida:**
-   `SMK_stat_type_cd`: Tipo de fumador
-   `DRK_YN`: Consumo de alcohol (Y/N)

**Muestreo:**
Para optimizar el rendimiento y tiempo de procesamiento, se utiliza un **muestreo del 10%** del dataset (~99,000 registros) en los pipelines de clustering y una fracción configurable para regresión y clasificación.

**Datasets Adicionales Disponibles:**
-   `heart_2020_cleaned.csv`: Datos del CDC 2020 sobre salud cardiovascular
-   `heart_2022_no_nans.csv`: Datos del CDC 2022 sin valores nulos
-   `heart_2022_with_nans.csv`: Datos del CDC 2022 sin procesar
-   `cardio_data_processed.csv`: Datos procesados de enfermedad cardiovascular

### 4.2. Limpieza y Preparación de Datos

El proceso se implementa principalmente en los scripts dentro de `heart-ml/scripts/` y se explora en los notebooks.

**Pipeline de Preparación:**

1. **Manejo de Valores Nulos:**
   - Eliminación de registros con valores faltantes en variables críticas
   - Imputación con mediana para variables numéricas cuando es apropiado
   - Validación de integridad post-limpieza

2. **Feature Engineering Avanzado:**

   Se crean más de 20 nuevas características derivadas para capturar relaciones no lineales y mejorar el poder predictivo:

   **Índices Corporales:**
   -   `bmi`: Índice de Masa Corporal = peso / (altura²)
   -   `waist_height_ratio`: Relación cintura-altura (indicador de obesidad central)

   **Indicadores Cardiovasculares:**
   -   `mean_arterial_pressure`: (2×DBP + SBP) / 3
   -   `pulse_pressure`: SBP - DBP
   -   `hypertension_category`: Categorización según American Heart Association

   **Perfiles Lipídicos:**
   -   `ldl_hdl_ratio`: Ratio LDL/HDL (riesgo cardiovascular)
   -   `tg_hdl_ratio`: Ratio triglicéridos/HDL
   -   `total_hdl_ratio`: Ratio colesterol total/HDL

   **Marcadores Hepáticos:**
   -   `ast_alt_ratio`: Ratio AST/ALT (indicador de función hepática)

   **Indicadores de Riesgo Compuestos:**
   -   `lifestyle_risk_score`: Puntaje combinado de tabaquismo y consumo de alcohol
   -   `metabolic_score`: Combinación de BMI, glucosa y perfil lipídico

   **Interacciones:**
   -   `age_bmi_interaction`: Edad × BMI
   -   `age_smoking_interaction`: Edad × estado de fumador

3. **Codificación de Variables:**
   - `sex_encoded`: Male=1, Female=0
   - `is_smoker`: Indicador binario de tabaquismo
   - `is_drinker`: Indicador binario de consumo de alcohol
   - Variables categóricas transformadas a variables dummy cuando es necesario

4. **Técnicas Especializadas por Tipo de Modelo:**

   **Clasificación:**
   -   **SMOTE (Synthetic Minority Over-sampling Technique):** Aplicado **solo en entrenamiento** para balancear clases minoritarias
   -   Prevención estricta de data leakage: el conjunto de test nunca es expuesto a SMOTE

   **Regresión:**
   -   **Detección y manejo de outliers:** Método IQR (Interquartile Range) con umbral configurable
   -   **Escalado robusto:** RobustScaler para minimizar impacto de valores extremos

   **Clustering:**
   -   **Normalización:** StandardScaler para igualar escalas de todas las features
   -   **Reducción dimensional:** UMAP antes del clustering para eliminar ruido

### 4.3. Modelado de Regresión

**Objetivo Principal:**
Predecir variables continuas relacionadas con la salud cardiovascular para identificar factores de riesgo y realizar estimaciones clínicas.

**Variables Objetivo:**
1. **BMI (Índice de Masa Corporal):** Indicador fundamental de obesidad
2. **Systolic BP:** Presión arterial sistólica
3. **Diastolic BP:** Presión arterial diastólica

**Estrategia de Modelado:**

1. **Algoritmos Implementados:**
   - **K-Nearest Neighbors (KNN):** Predicción basada en k vecinos más cercanos
     - Búsqueda de hiperparámetros: n_neighbors, weights, metric
     - Validación cruzada: 5 folds

   - **Ridge Regression:** Regresión lineal con regularización L2
     - Búsqueda del parámetro alpha óptimo (0.001 a 1000)
     - Previene overfitting mediante penalización de coeficientes grandes

   - **Random Forest Regressor:** Ensemble de árboles de decisión
     - Hiperparámetros optimizados: n_estimators, max_depth, min_samples_split/leaf
     - Captura relaciones no lineales complejas

2. **Pipeline de Entrenamiento:**
   - División train/test: 80/20 con stratificación cuando es posible
   - Detección y remoción de outliers solo en conjunto de entrenamiento (método IQR)
   - Escalado robusto con RobustScaler (ajustado solo en train)
   - GridSearchCV para optimización de hiperparámetros
   - Evaluación con múltiples métricas: RMSE, MAE, R², MAPE

**Resultados Obtenidos:**

**Predicción de BMI (Éxito):**
- **Mejor Modelo:** Ridge Regression
- **Métricas de Rendimiento:**
  - R² = **0.6023** (buen ajuste, explica 60% de la varianza)
  - RMSE = **10.26 kg/m²**
  - MAE = **7.58 kg/m²**
  - MAPE = **5.98%** (error porcentual bajo)
- **Interpretación:** El modelo captura efectivamente la relación entre las características de salud y el BMI
- **Features más importantes:** Peso, altura, circunferencia de cintura, edad

**Comparación de Modelos (para BMI):**
| Modelo | R² | RMSE | MAE | MAPE |
|--------|-----|------|-----|------|
| KNN | 0.5087 | 11.40 | 8.17 | 6.39% |
| Ridge | **0.6023** | **10.26** | **7.58** | **5.98%** |
| Random Forest | 0.5949 | 10.35 | 7.55 | 5.94% |

**Desafíos Identificados - Predicción de Presión Arterial:**
-   **Problema:** Modelos para `systolic_bp` y `diastolic_bp` mostraron R² negativo en intentos iniciales
-   **Causa Raíz:** **Calidad de datos comprometida** - el 93.6% de los valores de presión arterial fueron imputados con la mediana, eliminando la varianza natural necesaria para el aprendizaje
-   **Aprendizaje Clave:** La imputación masiva de datos puede destruir patrones reales y hacer imposible el modelado efectivo
-   **Solución:** Cambio de estrategia hacia la predicción de BMI usando datos originales de mejor calidad

**Visualizaciones Generadas:**
- Comparación de métricas entre modelos (gráficos de barras)
- Scatter plots: Predicciones vs Valores Reales
- Análisis de residuos (distribución y patrones)
- Q-Q plots para validar normalidad de residuos
- Feature importance (Random Forest)

**Exploración Detallada:**
Consultar el notebook `heart-ml/notebooks/03_modelado_regresion.ipynb` para análisis exploratorio completo, visualizaciones y experimentos adicionales.

**Ubicación de Artefactos:**
- Modelos entrenados: `data/06_models/regression/`
- Métricas y reportes: `data/08_reporting/regression/`

### 4.4. Modelado de Clasificación

**Objetivo Principal:**
Predecir la presencia de enfermedad cardiovascular (`has_heart_disease`) en pacientes basándose en sus características demográficas, clínicas y de estilo de vida. Este es un problema de **clasificación binaria** crítico para la identificación temprana de riesgo cardiovascular.

**Estrategia de Modelado:**

1. **Manejo del Desbalance de Clases:**
   - **Problema Inicial:** Desbalance significativo entre clases (pacientes sanos vs. con enfermedad)
   - **Solución Implementada:** SMOTE (Synthetic Minority Over-sampling Technique)
     - Aplicado **exclusivamente en el conjunto de entrenamiento**
     - Genera muestras sintéticas de la clase minoritaria mediante interpolación
     - Parámetro: `k_neighbors=5`
     - **Prevención de Data Leakage:** El conjunto de test NUNCA es expuesto a SMOTE

2. **Algoritmos Implementados:**

   **K-Nearest Neighbors (KNN):**
   - Escalado obligatorio con StandardScaler
   - Hiperparámetros optimizados:
     - `n_neighbors`: [10, 15, 20, 30, 50]
     - `weights`: ['uniform', 'distance']
     - `metric`: ['euclidean', 'manhattan']
   - Validación cruzada: 5 folds

   **Logistic Regression:**
   - Escalado con StandardScaler
   - Hiperparámetros optimizados:
     - `C`: [0.001, 0.01, 0.1, 1, 10, 100] (regularización inversa)
     - `penalty`: ['l1', 'l2']
     - `class_weight`: ['balanced']
   - Validación cruzada: 5 folds

   **Random Forest Classifier:**
   - No requiere escalado (invariante a escala)
   - Hiperparámetros optimizados:
     - `n_estimators`: [100, 200]
     - `max_depth`: [10, 20, None]
     - `min_samples_split`: [2, 5]
     - `min_samples_leaf`: [1, 2]
     - `max_features`: ['sqrt', 'log2']
     - `class_weight`: ['balanced']
   - Validación cruzada: 3 folds

3. **Optimización de Threshold:**
   - **Problema:** El threshold por defecto (0.5) no siempre maximiza F1-Score
   - **Solución:** Búsqueda del threshold óptimo usando precision-recall curve
   - **Objetivo:** Maximizar F1-Score (balance entre precision y recall)
   - Se generan métricas para ambos thresholds (0.5 y optimizado)

4. **Métricas de Evaluación:**
   - **Accuracy:** Proporción total de predicciones correctas
   - **Precision:** Proporción de positivos predichos que son correctos (evita falsos positivos)
   - **Recall (Sensitivity):** Proporción de positivos reales detectados (evita falsos negativos)
   - **F1-Score:** Media armónica de precision y recall
   - **ROC-AUC:** Área bajo la curva ROC (métrica principal de optimización)

**Resultados Obtenidos:**

**Mejor Modelo:** Logistic Regression
- **ROC-AUC:** **0.8660** (excelente capacidad discriminativa)
- **Métricas con threshold optimizado:**
  - Accuracy: 0.7882
  - Precision: 0.2726
  - Recall: **0.7721** (alta sensibilidad - detecta 77% de casos positivos)
  - F1-Score: 0.4029

**Comparación de Modelos:**

| Modelo | ROC-AUC | Accuracy | Precision | Recall | F1-Score |
|--------|---------|----------|-----------|--------|----------|
| KNN | 0.7967 | 0.8901 | 0.4129 | 0.4438 | 0.4278 |
| **Logistic Regression** | **0.8660** | 0.7882 | 0.2726 | **0.7721** | 0.4029 |
| Random Forest | 0.8401 | 0.9011 | 0.4567 | 0.3604 | 0.4029 |

**Análisis de Resultados:**

**Trade-offs Identificados:**
- **Logistic Regression:** Mejor ROC-AUC y recall más alto → Ideal para screening (minimiza falsos negativos)
- **Random Forest:** Mayor accuracy y precision → Mejor para confirmación diagnóstica
- **KNN:** Rendimiento balanceado pero inferior en ROC-AUC

**Interpretación Clínica:**
- El modelo de Logistic Regression es preferible en contexto médico porque:
  - **Alto Recall (77%):** Detecta la mayoría de casos con enfermedad cardiovascular
  - **Trade-off aceptable:** Menor precision (más falsos positivos) es preferible a no detectar casos reales
  - En medicina preventiva, es mejor pecar por exceso de precaución

**Análisis de Overfitting/Underfitting:**
- Gap train-test ROC-AUC < 0.1 → No hay overfitting significativo
- ROC-AUC > 0.75 en todos los modelos → No hay underfitting
- Modelos generalizan bien a datos no vistos

**Features más Importantes (Random Forest):**
Top 5 características predictivas:
1. `age` (edad)
2. `systolic_bp` (presión sistólica)
3. `bmi` (índice de masa corporal)
4. `ldl_hdl_ratio` (ratio de colesterol)
5. `lifestyle_risk_score` (puntaje de riesgo por estilo de vida)

**Visualizaciones Generadas:**
- Comparación de métricas entre modelos (train vs test)
- Curvas ROC de todos los modelos en un gráfico
- Matrices de confusión individuales
- Feature importance (Random Forest)
- Precision-Recall curves

**Exploración Detallada:**
Consultar el notebook `heart-ml/notebooks/04_modelado_clasificacion.ipynb` para análisis exploratorio, experimentos con diferentes técnicas de balanceo y visualizaciones interactivas.

**Ubicación de Artefactos:**
- Modelos entrenados: `data/06_models/classification/`
- Métricas y reportes: `data/08_reporting/classification/`
- Visualizaciones: `data/08_reporting/classification/*.png`

### 4.5. Modelado de Clustering (Análisis de Segmentación)

Esta es una de las áreas clave del proyecto, diseñada para descubrir perfiles de pacientes de forma no supervisada. La implementación final representa una **evolución significativa** con mejoras sustanciales en calidad de segmentación.

**Objetivo Principal:**
Identificar grupos naturales de pacientes con perfiles de salud cardiovascular similares para:
- Personalizar intervenciones médicas por segmento
- Identificar patrones de riesgo no evidentes
- Segmentar población para estudios epidemiológicos
- Descubrir subgrupos con características homogéneas sin etiquetas previas

**Evolución del Enfoque de Clustering:**

**Fase 1: K-Means Tradicional (Problemas Iniciales)**
- **Resultado:** Silhouette Score ~0.1 (muy bajo)
- **Problema:** Tendencia a seleccionar K=2 clusters (poco informativo clínicamente)
- **Limitaciones:** K-Means asume clusters esféricos de tamaño similar
- **Solución Implementada:** Penalización de K=2 y bonificación de rangos K=3-6

**Fase 2: HDBSCAN sin Optimización (Problemas Intermedios)**
- **Resultado:** Silhouette Score negativo, 18% de ruido
- **Problema:** Hiperparámetros no adaptados al tamaño del dataset
- **Aprendizaje:** HDBSCAN requiere tuning cuidadoso

**Fase 3: Pipeline Optimizado (Enfoque Final Exitoso) ✓**

**Arquitectura del Pipeline:**

1. **Escalado de Features:**
   - **Algoritmo:** StandardScaler
   - **Justificación:** Iguala la importancia de todas las variables (edad, colesterol, presión arterial tienen escalas diferentes)
   - Aplicado a 21 features seleccionadas

2. **Reducción de Dimensionalidad con UMAP:**
   - **Algoritmo:** UMAP (Uniform Manifold Approximation and Projection)
   - **Ventajas sobre t-SNE:**
     - **240x más rápido** que t-SNE
     - Preserva estructura global y local simultáneamente
     - Consistente entre ejecuciones con `random_state`
   - **Hiperparámetros Optimizados:**
     - `n_components`: 10 (espacio reducido óptimo)
     - `n_neighbors`: 15-30 (adaptativo según tamaño del dataset)
     - `min_dist`: 0.1 (balance entre aglomeración y separación)
   - **Impacto:** Elimina ruido y captura estructura latente de alta dimensión

3. **Clustering Basado en Densidad con HDBSCAN:**
   - **Algoritmo:** HDBSCAN (Hierarchical Density-Based Spatial Clustering of Applications with Noise)
   - **Ventajas:**
     - Detecta clusters de formas arbitrarias (no asume esferas)
     - Identifica automáticamente el número óptimo de clusters
     - Robusto a ruido (marca outliers como cluster -1)
     - Clusters de diferentes densidades y tamaños
   - **Hiperparámetros Optimizados:**
     - `min_cluster_size`: Adaptativo (1-2% del dataset)
     - `min_samples`: Adaptativo según densidad de datos
     - `cluster_selection_epsilon`: 0.5
   - **Alternativa para Grandes Volúmenes:** MiniBatchKMeans (10x más rápido)

**Resultados Obtenidos:**

**Métricas de Calidad:**
- **Silhouette Score:** **0.8235** (excelente - mejoró de 0.1 a 0.82)
- **Davies-Bouldin Index:** **0.2799** (bajo es mejor - indica clusters bien separados)
- **Número de Clusters:** 4 grupos identificados
- **Ruido:** <2% (drástica reducción desde 18% inicial)

**Interpretación de Métricas:**
- Silhouette > 0.7: Clusters muy bien definidos y separados
- Davies-Bouldin < 0.5: Mínima superposición entre clusters
- Calidad comparable a clustering supervisado

**Perfiles de los 4 Clusters Identificados:**

| Cluster | Edad | BMI | SBP | DBP | Colesterol | HDL | Triglicéridos | Glucosa | Tamaño |
|---------|------|-----|-----|-----|------------|-----|---------------|---------|--------|
| **0 - Saludables Jóvenes** | 40.7 | 22.5 | 116.6 | 73.1 | 193.9 | **66.5** | 95.7 | 93.9 | 13,587 |
| **1 - Adultos Moderados** | 52.4 | 23.3 | 120.8 | 74.2 | 197.4 | 59.6 | 111.5 | 97.5 | 31,676 |
| **2 - Riesgo Metabólico** | 44.8 | **24.7** | **125.1** | **78.4** | 197.2 | **54.1** | **163.7** | **104.7** | 35,250 |
| **3 - Edad Avanzada** | **50.3** | 24.4 | 124.2 | 76.9 | **190.6** | **50.6** | 135.2 | 102.6 | 18,622 |

**Caracterización Clínica de Clusters:**

**Cluster 0 - "Saludables Jóvenes" (13.7%):**
- Pacientes más jóvenes (promedio 41 años)
- BMI más bajo (22.5 - rango saludable)
- Presión arterial óptima
- **Mejor perfil lipídico:** HDL alto (66.5), triglicéridos bajos
- Glucosa en rango normal
- **Perfil:** Bajo riesgo cardiovascular

**Cluster 1 - "Adultos de Mediana Edad Moderados" (31.9%):**
- Mayor edad (52 años)
- Presión arterial ligeramente elevada
- Perfil lipídico moderado
- **Perfil:** Riesgo moderado, requiere monitoreo

**Cluster 2 - "Síndrome Metabólico" (35.5% - grupo más grande):**
- BMI en sobrepeso (24.7)
- **Hipertensión grado 1** (125/78)
- **Dislipidemia:** HDL bajo, triglicéridos muy altos (163.7)
- Glucosa elevada (prediabetes)
- **Perfil:** Alto riesgo metabólico - intervención prioritaria

**Cluster 3 - "Edad Avanzada con Factores de Riesgo" (18.8%):**
- Edad avanzada (50 años)
- HDL muy bajo (50.6) - factor de riesgo
- Presión arterial elevada
- **Perfil:** Riesgo cardiovascular por edad y factores combinados

**Validación de Clusters:**

1. **Validación Clínica:**
   - Clusters tienen relevancia predictiva sobre condiciones de salud
   - Segmentación alineada con conocimiento médico de factores de riesgo

2. **Análisis de Estabilidad (Bootstrap):**
   - Clusters reproducibles en múltiples muestras
   - Garantiza robustez de la segmentación

3. **Métodos Complementarios Explorados:**
   - **Clustering Jerárquico:** Dendrogramas revelaron estructura anidada
   - Ayudó a validar el número óptimo de clusters

**Visualizaciones Generadas:**
- Proyección 2D de clusters (UMAP)
- Distribución de features por cluster (box plots)
- Heatmap de perfiles de cluster
- Dendrogramas jerárquicos
- Validación de calidad (silhouette plots)

**Aplicaciones Prácticas:**
- **Medicina Preventiva:** Intervenciones diferenciadas por cluster
- **Cluster 2 (Síndrome Metabólico):** Prioridad en programas de cambio de estilo de vida
- **Cluster 0 (Saludables):** Enfoque en mantenimiento y prevención primaria
- **Clusters 1 y 3:** Monitoreo regular y prevención secundaria

**Exploración Detallada:**
Consultar el notebook `heart-ml/notebooks/06_analisis_clustering_final.ipynb` para:
- Análisis exhaustivo de perfiles
- Visualizaciones interactivas
- Comparación con métodos alternativos
- Validación estadística

**Pipeline de Ejecución:**
El proceso completo está orquestado en:
- DAG: `airflow/dags/heart_ml_clustering_dag.py`
- Lógica: `heart-ml/scripts/clustering_pipeline_logic.py`

**Ubicación de Artefactos:**
- Modelos: `data/06_models/clustering_pipeline/` (scaler, UMAP, HDBSCAN)
- Métricas: `data/08_reporting/clustering_pipeline/clustering_metrics.json`
- Perfiles: `data/08_reporting/clustering_pipeline/cluster_profiles.csv`
- Visualizaciones: `data/08_reporting/clustering_pipeline/*.png`

## 5. Evolución del Proyecto y Decisiones de Diseño

El estado actual del proyecto es el resultado de un proceso iterativo de mejora y solución de problemas.

-   **Problema Inicial con K-Means:** Los primeros intentos con K-Means arrojaron un Silhouette Score bajo (~0.1) y tendían a proponer K=2 clusters, lo cual era poco informativo clínicamente.
-   **Solución:** Se implementó una lógica para penalizar la selección de K=2 y bonificar rangos más útiles (K=3-6), mejorando la granularidad de los segmentos.

-   **Desafíos con HDBSCAN:** Las primeras versiones con HDBSCAN producían un Silhouette Score negativo y un alto porcentaje de "ruido" (18%), indicando que los parámetros no eran óptimos.
-   **Solución:** Se optimizaron los hiperparámetros de UMAP (`n_components`, `n_neighbors`) y HDBSCAN (`min_cluster_size`, `min_samples`) de forma adaptativa según el tamaño del dataset, logrando clusters bien definidos y una drástica reducción del ruido.

-   **Mejoras de Rendimiento:**
    -   Se reemplazó `t-SNE` por `UMAP` para la visualización y reducción de dimensionalidad, logrando un **speedup de hasta 240x**.
    -   Se implementó `MiniBatchKMeans` como alternativa a `KMeans` para grandes volúmenes de datos, con un **speedup de 10x**.

-   **Validación Robusta:** Se añadieron al pipeline análisis de **validación clínica** (para asegurar que los clusters tuvieran relevancia predictiva sobre condiciones de salud) y **análisis de estabilidad con bootstrap** (para garantizar que los clusters fueran reproducibles).

## 6. Guía de Uso del Sistema

### 6.1. Requisitos Previos

-   **Docker:** [Instrucciones de instalación](https://docs.docker.com/get-docker/)
-   **Docker Compose:** Generalmente se incluye con la instalación de Docker.

### 6.2. Ejecución del Entorno Completo con Airflow

El proyecto está configurado para ser gestionado a través de Docker y Apache Airflow.

1.  **Levantar los Servicios:**
    Para iniciar todos los servicios (Airflow, Postgres, etc.), ejecuta el siguiente comando desde la raíz del proyecto. Este comando reconstruirá las imágenes si hay cambios y arrancará los contenedores en segundo plano.
    ```bash
    docker-compose -f heart-ml/docker-compose-airflow.yml up --build -d
    ```

2.  **Acceder a la Interfaz de Airflow:**
    -   **URL:** `http://localhost:8080`
    -   **Credenciales por defecto:**
        -   **Usuario:** `airflow`
        -   **Contraseña:** `airflow`

3.  **Ejecutar un Pipeline (DAG):**
    -   Dentro de la interfaz de Airflow, verás los DAGs disponibles (ej. `heart_ml_clustering_pipeline`).
    -   Para activarlo, desliza el interruptor de "pausado" a "activo".
    -   Para una ejecución manual, haz clic en el DAG y luego en el botón de "Play" (▶️) con la opción "Trigger DAG".

4.  **Ver los Logs:**
    Puedes monitorear el progreso y ver los logs de cada tarea directamente en la interfaz de Airflow, haciendo clic en las tareas del grafo del DAG.

5.  **Detener los Servicios:**
    ```bash
    docker-compose -f heart-ml/docker-compose-airflow.yml down
    ```

### 6.3. Ejecución Manual de Scripts (Sin Airflow)

Si prefieres ejecutar los scripts de modelado manualmente:

1.  **Activa el entorno virtual:**
    ```bash
    cd heart-ml/
    source ../.venv/bin/activate 
    ```
2.  **Ejecuta el script deseado:**
    ```bash
    # Ejemplo para el pipeline de clustering
    python scripts/clustering_pipeline_logic.py load_and_prepare
    python scripts/clustering_pipeline_logic.py scale
    python scripts/clustering_pipeline_logic.py reduce
    python scripts/clustering_pipeline_logic.py cluster
    python scripts/clustering_pipeline_logic.py evaluate
    ```

### 6.4. Modificación de Parámetros

-   **Parámetros del Pipeline de Clustering:** Para modificar parámetros como la fracción de muestreo (`SAMPLE_FRACTION`) o los hiperparámetros de UMAP/HDBSCAN, edita el archivo `heart-ml/scripts/clustering_pipeline_logic.py`.
-   **Parámetros de Kedro:** Para configuraciones más avanzadas de Kedro, puedes modificar los archivos en `heart-ml/conf/base/`.

### 6.5. Uso de Kedro y Visualización

Kedro es el framework subyacente que estructura el proyecto.

-   **Visualización del Pipeline (Kedro-Viz):** Para entender visualmente el flujo de datos y las dependencias entre tareas, puedes usar Kedro-Viz.
    -   Asegúrate de tener las dependencias instaladas: `pip install -r heart-ml/requirements.txt`.
    -   Ejecuta el siguiente comando desde el directorio `heart-ml/`:
        ```bash
        kedro viz
        ```
    -   Esto abrirá un servidor local en `http://127.0.0.1:4141/`.

### 6.6. Jupyter Notebooks

Para análisis exploratorio, los notebooks son una herramienta fundamental.
-   **Ubicación:** `heart-ml/notebooks/`
-   **Uso:** Puedes ejecutar un entorno de Jupyter dentro del contexto del proyecto Kedro para tener acceso al catálogo de datos y otras configuraciones. Desde el directorio `heart-ml/`, ejecuta:
    ```bash
    kedro jupyter lab
    ```
