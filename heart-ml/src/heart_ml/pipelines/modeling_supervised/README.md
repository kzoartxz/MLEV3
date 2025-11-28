# Pipeline de Modelado Supervisado - Clasificación

## Descripción General

Este pipeline implementa un flujo completo de **clasificación binaria** para predecir enfermedad cardiovascular (`has_heart_disease`). Incluye preparación de datos con SMOTE, entrenamiento de 3 modelos, optimización de thresholds, evaluación exhaustiva y visualización de resultados.

## Objetivo del Modelado

**Pregunta de Negocio:**
¿Podemos predecir si un paciente tiene enfermedad cardiovascular basándonos en sus características demográficas, clínicas y de estilo de vida?

**Objetivo Técnico:**
Desarrollar un modelo de clasificación que maximice la **detección temprana** de pacientes con riesgo cardiovascular (alto recall) manteniendo precisión aceptable.

**Aplicación Clínica:**
- **Screening médico:** Identificar pacientes que requieren evaluación adicional
- **Prevención primaria:** Intervenir antes de eventos cardiovasculares
- **Priorización de recursos:** Focalizar atención en pacientes de alto riesgo

## Datos Utilizados

**Dataset:**
- Origen: `smoking_driking_dataset_Ver01.csv`
- Registros procesados: ~99,000 (después de muestreo y limpieza)
- División: 80% entrenamiento, 20% test

**Variable Objetivo:**
- `has_heart_disease`: Binaria (0 = sin enfermedad, 1 = con enfermedad)
- Desbalance de clases: Requiere técnicas de balanceo (SMOTE)

**Features Utilizadas (21 variables):**

**Demográficas:**
- `age`: Edad (factor de riesgo principal)
- `sex_encoded`: Sexo (Male=1, Female=0)

**Antropométricas:**
- `bmi`: Índice de masa corporal
- `waist_height_ratio`: Relación cintura-altura

**Cardiovasculares:**
- `systolic_bp`, `diastolic_bp`: Presión arterial
- `mean_arterial_pressure`: Presión arterial media
- `pulse_pressure`: Diferencia sistólica-diastólica
- `hypertension_category`: Categoría de hipertensión

**Perfil Lipídico:**
- `tot_chole`: Colesterol total
- `HDL_chole`, `LDL_chole`: Colesterol HDL y LDL
- `triglyceride`: Triglicéridos
- `ldl_hdl_ratio`, `tg_hdl_ratio`: Ratios de lípidos

**Marcadores Metabólicos:**
- `BLDS`: Glucosa en sangre
- `hemoglobin`: Hemoglobina
- `serum_creatinine`: Función renal

**Hepáticos:**
- `SGOT_AST`, `SGOT_ALT`: Enzimas hepáticas
- `gamma_GTP`: Marcador hepático
- `ast_alt_ratio`: Ratio de enzimas

**Estilo de Vida:**
- `is_smoker`: Indicador de tabaquismo
- `is_drinker`: Indicador de consumo de alcohol
- `lifestyle_risk_score`: Puntaje combinado de riesgo

**Features Excluidas (para prevenir data leakage):**
- Variables que podrían ser consecuencia de la enfermedad
- Variables con alta correlación con el target que causarían sobreajuste

## Arquitectura del Pipeline

```
data_preparation_cardio (prerequisito)
    ↓
prepare_data_with_smote
    ↓
    ├─→ train_knn_model ────────┐
    ├─→ train_logreg_model ─────┤  (paralelo)
    └─→ train_rf_model ─────────┘
               ↓
        evaluate_models
               ↓
         plot_results
               ↓
         save_models
```

## Modelos Implementados

### 1. K-Nearest Neighbors (KNN)
- **Escalado**: StandardScaler (obligatorio)
- **Hiperparámetros optimizados**:
  - `n_neighbors`: [10, 15, 20, 30, 50]
  - `weights`: ['uniform', 'distance']
  - `metric`: ['euclidean', 'manhattan']
- **Validación cruzada**: 5 folds
- **Métrica de optimización**: ROC-AUC

### 2. Logistic Regression
- **Escalado**: StandardScaler (obligatorio)
- **Hiperparámetros optimizados**:
  - `C`: [0.001, 0.01, 0.1, 1, 10, 100]
  - `penalty`: ['l1', 'l2']
  - `class_weight`: ['balanced']
- **Validación cruzada**: 5 folds
- **Métrica de optimización**: ROC-AUC

### 3. Random Forest Classifier
- **Escalado**: No requiere
- **Hiperparámetros optimizados**:
  - `n_estimators`: [100, 200]
  - `max_depth`: [10, 20, None]
  - `min_samples_split`: [2, 5]
  - `min_samples_leaf`: [1, 2]
  - `max_features`: ['sqrt', 'log2']
  - `class_weight`: ['balanced']
- **Validación cruzada**: 3 folds (reducido por velocidad)
- **Métrica de optimización**: ROC-AUC

## Características Principales

### SMOTE (Balanceo de Clases)
- Aplica **solo en entrenamiento** para prevenir data leakage
- Genera muestras sintéticas de la clase minoritaria
- Parámetro: `k_neighbors=5`

### Optimización de Threshold
- Encuentra el threshold óptimo que maximiza **F1-Score**
- Usa precision-recall curve
- Genera métricas con threshold 0.5 (default) y optimizado

### Métricas Calculadas
Para cada modelo se calculan:
- **Accuracy**: Proporción de predicciones correctas
- **Precision**: Proporción de positivos predichos correctamente
- **Recall**: Proporción de positivos reales detectados
- **F1-Score**: Media armónica de precision y recall
- **ROC-AUC**: Área bajo la curva ROC

Conjuntos evaluados:
- Train (para detectar overfitting)
- Test con threshold 0.5
- Test con threshold optimizado

### Visualizaciones Generadas
1. **Comparación de métricas**: Barras agrupadas de train vs test
2. **Curvas ROC**: Todas los modelos en un solo gráfico
3. **Matrices de confusión**: Una por modelo
4. **Feature importance**: Top 20 features (Random Forest)

## Nodos del Pipeline

### 1. `prepare_data_with_smote`
**Función**: Balancear clases con SMOTE

**Inputs**:
- `classification_X_train`: Features de entrenamiento
- `classification_X_test`: Features de test
- `classification_y_train`: Target de entrenamiento
- `classification_y_test`: Target de test
- `params:classification`: Parámetros de configuración

**Outputs**:
- `classification_X_train_balanced`: Features balanceadas
- `classification_X_test_passthrough`: Features de test sin cambios
- `classification_y_train_balanced`: Target balanceado
- `classification_y_test_passthrough`: Target de test sin cambios

### 2. `train_knn_model`
**Función**: Entrenar KNN con GridSearchCV

**Inputs**:
- `classification_X_train_balanced`
- `classification_y_train_balanced`
- `params:classification`

**Outputs**:
- `knn_model`: Modelo KNN entrenado con scaler adjunto

### 3. `train_logreg_model`
**Función**: Entrenar Logistic Regression con GridSearchCV

**Inputs**:
- `classification_X_train_balanced`
- `classification_y_train_balanced`
- `params:classification`

**Outputs**:
- `logreg_model`: Modelo LogReg entrenado con scaler adjunto

### 4. `train_rf_model`
**Función**: Entrenar Random Forest con GridSearchCV

**Inputs**:
- `classification_X_train_balanced`
- `classification_y_train_balanced`
- `params:classification`

**Outputs**:
- `rf_model`: Modelo RF entrenado

### 5. `evaluate_models`
**Función**: Evaluar todos los modelos con threshold optimization

**Inputs**:
- `knn_model`, `logreg_model`, `rf_model`
- `classification_X_train_balanced`, `classification_X_test_passthrough`
- `classification_y_train_balanced`, `classification_y_test_passthrough`

**Outputs**:
- `classification_metrics`: Lista de diccionarios con métricas

### 6. `plot_results`
**Función**: Generar todas las visualizaciones

**Inputs**:
- `classification_metrics`
- `classification_y_test_passthrough`
- `classification_X_train_balanced`
- `rf_model`

**Outputs**:
- `classification_plots`: Diccionario con figuras matplotlib

### 7. `save_models`
**Función**: Preparar modelos y métricas para guardado

**Inputs**:
- `knn_model`, `logreg_model`, `rf_model`
- `classification_metrics`
- `classification_X_train_balanced`

**Outputs**:
- `classification_model_artifacts`: Diccionario con modelos, features, métricas

## Uso del Pipeline

### Ejecución completa
```bash
kedro run --pipeline modeling_supervised
```

### Ejecución por tags
```bash
# Solo entrenamiento
kedro run --tags training

# Solo evaluación
kedro run --tags evaluation

# Solo visualización
kedro run --tags visualization
```

### Ejecución de nodos específicos
```bash
# Solo KNN
kedro run --nodes train_knn_model

# Solo Random Forest
kedro run --nodes train_rf_model
```

## Configuración

Los parámetros se encuentran en: `conf/base/parameters_modeling_supervised.yml`

### Parámetros principales
```yaml
classification:
  random_state: 42
  scoring_metric: 'roc_auc'
  smote_k_neighbors: 5

  # Grids de hiperparámetros
  knn_param_grid: {...}
  logreg_param_grid: {...}
  rf_param_grid: {...}
```

## Prevención de Data Leakage

El pipeline implementa las siguientes medidas:

1. **SMOTE solo en train**: No se aplica al conjunto de test
2. **Scalers ajustados en train**: Se guardan con los modelos
3. **Threshold optimizado en test**: Se calcula con datos no vistos
4. **Features excluidas**: Variables que podrían ser targets (BP, BMI)

## Outputs del Pipeline

### Modelos guardados
- `data/06_models/classification/knn.pkl`
- `data/06_models/classification/logistic_regression.pkl`
- `data/06_models/classification/random_forest.pkl`
- `data/06_models/classification/feature_names.pkl`

### Métricas
- `data/08_reporting/classification/metrics_YYYYMMDD_HHMMSS.json`
- `data/08_reporting/classification/summary_YYYYMMDD_HHMMSS.txt`

### Visualizaciones
- `data/08_reporting/classification/classification_metrics_comparison.png`
- `data/08_reporting/classification/roc_curves.png`
- `data/08_reporting/classification/confusion_matrices.png`
- `data/08_reporting/classification/feature_importance.png`

## Detección de Overfitting/Underfitting

El pipeline automáticamente detecta:

- **Overfitting**: `train_roc_auc - test_roc_auc > 0.1`
- **Underfitting**: `test_roc_auc < 0.6`

Se imprime una advertencia en logs si se detecta alguna de estas condiciones.

## Resultados Reales Obtenidos

### Comparación de Modelos

| Modelo | ROC-AUC | Accuracy | Precision | Recall | F1-Score |
|--------|---------|----------|-----------|--------|----------|
| KNN | 0.7967 | 0.8901 | 0.4129 | 0.4438 | 0.4278 |
| **Logistic Regression** | **0.8660** | 0.7882 | 0.2726 | **0.7721** | 0.4029 |
| Random Forest | 0.8401 | 0.9011 | 0.4567 | 0.3604 | 0.4029 |

### Mejor Modelo: Logistic Regression

**Métricas de Rendimiento:**
```
================================================================================
MEJOR MODELO: Logistic Regression
================================================================================
ROC-AUC (test): 0.8660
Accuracy (test): 0.7882
Precision (test): 0.2726
Recall (test): 0.7721
F1-Score (test): 0.4029

INTERPRETACIÓN CLÍNICA:
- Alto Recall (77%): Detecta la mayoría de pacientes con enfermedad cardiovascular
- Trade-off aceptable: Menor precision (más falsos positivos) es preferible
  a no detectar casos reales en contexto médico preventivo
- ROC-AUC de 0.866 indica excelente capacidad discriminativa

FEATURES MÁS IMPORTANTES:
1. age (edad)
2. systolic_bp (presión sistólica)
3. bmi (índice de masa corporal)
4. ldl_hdl_ratio (ratio de colesterol LDL/HDL)
5. lifestyle_risk_score (puntaje de riesgo por estilo de vida)
================================================================================
```

### Análisis de Trade-offs

**Logistic Regression (Recomendado para Screening):**
- Mejor ROC-AUC (0.8660)
- Recall más alto (77.2%) - minimiza falsos negativos
- Ideal para detección temprana

**Random Forest (Mejor para Confirmación):**
- Mayor accuracy (90.1%)
- Mayor precision (45.7%)
- Útil cuando se requiere certeza

**KNN (Rendimiento Balanceado):**
- Métricas intermedias
- Más sensible a la calidad de datos

## Dependencias

El pipeline requiere que se haya ejecutado previamente:
- `data_preparation_cardio` pipeline (para generar los datasets de entrada)

## Extensibilidad

Para agregar nuevos modelos:

1. Crear función de entrenamiento en `nodes.py`
2. Agregar nodo en `pipeline.py`
3. Actualizar `evaluate_all_models()` para incluir el nuevo modelo
4. Agregar parámetros en `parameters_modeling_supervised.yml`

## Notas Importantes

- **Tiempo de ejecución**: ~10-30 minutos dependiendo del tamaño del dataset
- **Memoria RAM**: Mínimo 8GB recomendado
- **CPU**: GridSearchCV usa `n_jobs=-1` (todos los cores)
- **Reproducibilidad**: Garantizada con `random_state=42`
