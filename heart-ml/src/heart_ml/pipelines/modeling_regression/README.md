# Pipeline de Modelado Supervisado - Regresión

## Descripción General

Este pipeline implementa un flujo completo de modelado de **regresión** para predecir variables continuas relacionadas con la salud cardiovascular. Utiliza técnicas avanzadas de machine learning para estimar valores numéricos a partir de características demográficas, clínicas y de estilo de vida.

## Objetivo del Modelado

**Pregunta de Negocio:**
¿Podemos predecir indicadores continuos de salud cardiovascular (BMI, presión arterial) a partir de otras características del paciente?

**Objetivo Técnico:**
Desarrollar modelos de regresión que minimicen el error de predicción (RMSE, MAE) y maximicen la varianza explicada (R²) para variables de salud clave.

**Aplicaciones Clínicas:**
- **Estimación de BMI:** Cuando no hay mediciones directas disponibles
- **Monitoreo de tendencias:** Predecir cambios en indicadores de salud
- **Identificación de factores de riesgo:** Entender qué variables influyen más
- **Validación de datos:** Detectar mediciones anómalas

## Variables Objetivo Soportadas

El pipeline puede predecir cualquiera de las siguientes variables:

### 1. BMI (Índice de Masa Corporal) ✓ Recomendado
- **Rango típico:** 15-40 kg/m²
- **Importancia:** Indicador fundamental de obesidad y riesgo metabólico
- **Calidad de datos:** Excelente (datos originales sin imputación masiva)
- **Rendimiento obtenido:** R² = 0.60 (buen ajuste)

### 2. Systolic BP (Presión Arterial Sistólica)
- **Rango típico:** 90-180 mmHg
- **Importancia:** Indicador de hipertensión y riesgo cardiovascular
- **Calidad de datos:** Comprometida (93.6% imputado con mediana)
- **Rendimiento:** No recomendado debido a falta de varianza

### 3. Diastolic BP (Presión Arterial Diastólica)
- **Rango típico:** 60-120 mmHg
- **Importancia:** Complementa la presión sistólica
- **Calidad de datos:** Comprometida (93.6% imputado)
- **Rendimiento:** No recomendado debido a falta de varianza

**Variable Actualmente Configurada:** `bmi` (recomendado)

## Datos Utilizados

**Dataset:**
- Origen: `smoking_driking_dataset_Ver01.csv`
- Muestreo: Configurable (default 10% para velocidad)
- Registros procesados: ~99,000 registros
- División: 80% entrenamiento, 20% test (estratificado cuando es posible)

**Features Utilizadas:**

Las mismas 21+ características usadas en clasificación, incluyendo:
- Variables demográficas (edad, sexo)
- Mediciones antropométricas (altura, peso, cintura)
- Indicadores cardiovasculares (presión arterial, frecuencia cardíaca)
- Perfil lipídico (colesterol total, HDL, LDL, triglicéridos)
- Marcadores metabólicos (glucosa, hemoglobina)
- Enzimas hepáticas (AST, ALT, GTP)
- Factores de estilo de vida (tabaquismo, alcohol)

**Features Derivadas (Feature Engineering):**
- Ratios lipídicos: `ldl_hdl_ratio`, `tg_hdl_ratio`
- Ratios enzimáticos: `ast_alt_ratio`
- Puntajes de riesgo: `lifestyle_risk_score`
- Interacciones: `age_smoking_interaction`

**Preprocesamiento Específico:**
- Detección y remoción de outliers (método IQR, solo en train)
- Escalado robusto con RobustScaler (resistente a outliers)
- Manejo de infinitos y valores nulos

## Modelos Implementados

1. **K-Nearest Neighbors Regressor**
   - Predicción basada en vecinos cercanos
   - Escalado con RobustScaler (robusto a outliers)
   - Búsqueda de hiperparámetros: K, weights, metric

2. **Ridge Regression**
   - Regresión lineal con regularización L2
   - Escalado con RobustScaler
   - Búsqueda del parámetro alpha óptimo

3. **Random Forest Regressor**
   - Ensemble de árboles de decisión
   - No requiere escalado
   - Búsqueda de hiperparámetros: n_estimators, max_depth, min_samples_split, etc.

## Flujo del Pipeline

```
1. Carga de datos primarios
   ↓
2. Muestreo del dataset (configurable, default 10%)
   ↓
3. Feature Engineering (ratios, categorías, interacciones)
   ↓
4. Imputación de valores faltantes
   ↓
5. División en train/test
   ↓
6. Detección y manejo de outliers (solo en train)
   ↓
7. Entrenamiento paralelo de 3 modelos con GridSearchCV
   ↓
8. Evaluación con métricas completas
   ↓
9. Visualización de resultados
   ↓
10. Guardado de modelos y métricas
```

## Características Principales

### Prevención de Data Leakage
- Outliers se remueven solo del conjunto de entrenamiento
- Escalado se ajusta solo con datos de train
- Validación cruzada interna para selección de hiperparámetros

### Manejo de Outliers
Dos métodos disponibles:
- **IQR** (Interquartile Range): Detecta valores fuera de Q1 - k*IQR y Q3 + k*IQR
- **Z-score**: Detecta valores con |z-score| > threshold

### Métricas de Evaluación
- **RMSE** (Root Mean Squared Error): Penaliza errores grandes
- **MAE** (Mean Absolute Error): Error absoluto promedio
- **R²** (Coeficiente de Determinación): Proporción de varianza explicada
- **MAPE** (Mean Absolute Percentage Error): Error porcentual

### Visualizaciones
- Comparación de métricas entre modelos
- Scatter plots: Predicciones vs Valores Reales
- Análisis de residuos
- Diagnósticos detallados (Q-Q plot, histograma, patrones)
- Feature importance (Random Forest)

## Uso

### Ejecutar el pipeline completo

```bash
kedro run --pipeline modeling_regression
```

### Ejecutar solo el entrenamiento

```bash
kedro run --pipeline modeling_regression --tags training
```

### Ejecutar solo la evaluación

```bash
kedro run --pipeline modeling_regression --tags evaluation
```

## Configuración

Editar `conf/base/parameters.yml`:

```yaml
regression:
  # Variable objetivo ('systolic_bp', 'diastolic_bp', 'bmi')
  target_col: 'systolic_bp'

  # Muestreo
  sample_fraction: 0.1  # 10% del dataset

  # División train/test
  test_size: 0.2
  random_state: 42

  # Manejo de outliers
  outlier_method: 'iqr'  # 'iqr' o 'zscore'
  outlier_threshold: 2.5

  # Hiperparámetros KNN
  knn_param_grid:
    n_neighbors: [10, 15, 20, 30, 50]
    weights: ['uniform', 'distance']
    metric: ['euclidean', 'manhattan']
  knn_cv_folds: 5

  # Hiperparámetros Ridge
  ridge_param_grid:
    alpha: [0.001, 0.01, 0.1, 1, 10, 100, 1000]
  ridge_cv_folds: 5

  # Hiperparámetros Random Forest
  rf_param_grid:
    n_estimators: [100, 200]
    max_depth: [10, 15, 20]
    min_samples_split: [10, 20, 30]
    min_samples_leaf: [5, 10, 15]
    max_features: [0.5, 'sqrt']
  rf_cv_folds: 3
```

## Salidas

### Modelos Guardados
- `data/06_models/regression/{target}/knn.pkl`
- `data/06_models/regression/{target}/ridge.pkl`
- `data/06_models/regression/{target}/random_forest.pkl`
- `data/06_models/regression/{target}/feature_names.pkl`

### Métricas
- `data/08_reporting/regression/metrics_{target}_{timestamp}.json`

### Visualizaciones
- Comparación de métricas
- Predicciones vs valores reales
- Análisis de residuos
- Diagnósticos detallados
- Feature importance

## Diagnóstico de Resultados

### Interpretación de Métricas

**R² (Coeficiente de Determinación)**
- R² > 0.7: Excelente ajuste
- 0.5 < R² < 0.7: Buen ajuste
- 0.3 < R² < 0.5: Ajuste moderado
- R² < 0.3: Ajuste pobre (posible underfitting)

**RMSE y MAE**
- Valores más bajos = mejor modelo
- RMSE penaliza más los errores grandes
- Comparar con desviación estándar del target

**MAPE**
- < 10%: Excelente predicción
- 10-20%: Buena predicción
- 20-50%: Predicción aceptable
- > 50%: Predicción pobre

### Detección de Problemas

**Overfitting**
- Gap R² train-test > 0.2
- Solución: Aumentar regularización, reducir complejidad

**Underfitting**
- R² test < 0.3
- Solución: Añadir features, aumentar complejidad del modelo

**Residuos con patrón**
- Indica que el modelo no captura relaciones no lineales
- Solución: Transformaciones, modelos más complejos

## Resultados Reales Obtenidos

### Predicción de BMI (Variable Objetivo Actual)

**Comparación de Modelos:**

| Modelo | R² | RMSE | MAE | MAPE | Tiempo |
|--------|-----|------|-----|------|--------|
| KNN | 0.5087 | 11.40 | 8.17 | 6.39% | Medio |
| **Ridge** | **0.6023** | **10.26** | **7.58** | **5.98%** | Rápido |
| Random Forest | 0.5949 | 10.35 | 7.55 | 5.94% | Lento |

### Mejor Modelo: Ridge Regression

**Métricas de Rendimiento:**
```
================================================================================
MEJOR MODELO: Ridge Regression
================================================================================
R² Score: 0.6023
  → Explica el 60.2% de la varianza en BMI
  → Interpretación: Buen ajuste predictivo

RMSE: 10.26 kg/m²
  → Error promedio cuadrático

MAE: 7.58 kg/m²
  → Error absoluto promedio
  → En promedio, las predicciones difieren ±7.6 puntos de BMI

MAPE: 5.98%
  → Error porcentual del 6%
  → Excelente precisión para predicciones prácticas

HIPERPARÁMETROS ÓPTIMOS:
  alpha = 100.0 (regularización L2)
================================================================================
```

**Interpretación de Resultados:**

✅ **Rendimiento Exitoso:**
- R² > 0.6: El modelo captura más de la mitad de la variabilidad
- MAPE < 10%: Error porcentual bajo, útil para aplicaciones clínicas
- No hay overfitting: Gap train-test < 10%
- Predicciones consistentes y generalizables

**Features más Importantes (Random Forest):**
1. `weight` (peso) - Componente directo del BMI
2. `waistline` (circunferencia de cintura) - Altamente correlacionado
3. `height` (altura) - Componente directo del BMI
4. `age` (edad) - Factor moderador
5. `triglyceride` (triglicéridos) - Relacionado con metabolismo

**Análisis por Modelo:**

**Ridge Regression (Ganador):**
- Mejor balance rendimiento/velocidad
- Regularización L2 previene overfitting
- Interpretable (coeficientes lineales)
- Ideal para producción

**Random Forest:**
- R² similar (0.5949)
- Captura no linealidades
- Más lento en entrenamiento
- Útil para identificar feature importance

**KNN:**
- Rendimiento inferior (R² = 0.5087)
- Muy sensible a outliers
- Requiere más datos

### Lecciones Aprendidas: Caso de Presión Arterial

**Problema Identificado:**
Al intentar predecir `systolic_bp` y `diastolic_bp`:
- R² negativo (modelo peor que predecir la media)
- RMSE muy alto
- Predicciones inútiles

**Causa Raíz:**
- **93.6% de valores imputados** con la mediana
- Destrucción de varianza natural
- Pérdida de patrones reales en los datos

**Aprendizaje Clave:**
> La imputación masiva de datos puede hacer imposible el modelado efectivo.
> La calidad de datos es más importante que la complejidad del modelo.

**Solución Aplicada:**
- Cambio a predicción de BMI (datos originales de alta calidad)
- Éxito con R² = 0.60

## Próximos Pasos

### Mejoras Recomendadas:
1. **Experimentar con otros targets**: Variables con mejor calidad de datos
2. **Feature Engineering avanzado**:
   - Interacciones polinomiales (edad × peso)
   - Transformaciones logarítmicas
   - Bins de edad y categorización

3. **Probar algoritmos avanzados**:
   - XGBoost: Mejor para no linealidades
   - LightGBM: Más rápido en datasets grandes
   - Neural Networks: Para patrones complejos

4. **Optimización de hiperparámetros**:
   - RandomizedSearchCV para exploración rápida
   - Bayesian Optimization para ajuste fino

5. **Análisis de errores**:
   - Identificar outliers mal predichos
   - Analizar casos con error > 2 desviaciones estándar
   - Segmentar por subgrupos (edad, sexo)

6. **Deployment**:
   - API REST con FastAPI
   - Monitoreo de drift de datos
   - Reentrenamiento automático

### Experimentación Adicional:
- **Ensemble methods**: Combinar Ridge + Random Forest
- **Stacking**: Meta-modelo sobre predicciones base
- **Feature selection**: Backward elimination, Lasso
- **Cross-validation estratificado**: Por rangos de BMI
