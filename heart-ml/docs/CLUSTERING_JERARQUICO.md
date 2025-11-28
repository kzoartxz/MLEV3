# Clustering Jerárquico - Guía de Uso y Comparación

## Resumen

Se ha añadido **clustering jerárquico** como método alternativo a K-Means en el script `/home/user/Escritorio/heart-ml/scripts/run_clustering_modeling.py`. Esto permite comparar dos enfoques de clustering y elegir el más apropiado para la segmentación de pacientes.

---

## Nuevas Funcionalidades

### 1. **Dendrograma**
Visualización jerárquica que muestra cómo se agrupan los pacientes en diferentes niveles de similitud.

**Función:** `plot_dendrogram()`
- Genera un dendrograma usando una muestra de datos (configurable)
- Muestra la estructura jerárquica de los clusters
- Ayuda a identificar el número óptimo de clusters visualmente
- Guardado en: `data/08_reporting/clustering/dendrogram.png`

**Interpretación del Dendrograma:**
- **Eje Y (Distancia):** Altura a la que se fusionan los clusters. Mayor altura = mayor diferencia entre clusters
- **Corte horizontal:** Determina el número de clusters. Cortar a diferentes alturas produce diferentes números de clusters
- **Ramas:** Cada rama representa un cluster; ramas más largas indican clusters más diferenciados

### 2. **Clustering Jerárquico**
Implementación completa con múltiples métodos de linkage.

**Función:** `perform_hierarchical_clustering()`

**Parámetros:**
- `n_clusters`: Número de clusters a extraer (usa el K óptimo de K-Means para comparación justa)
- `method`: Método de linkage
  - `'ward'` (default): Minimiza la varianza dentro de clusters - **recomendado para la mayoría de casos**
  - `'complete'`: Máxima distancia entre clusters - bueno para clusters compactos
  - `'average'`: Distancia promedio entre clusters - compromiso entre ward y complete
  - `'single'`: Mínima distancia entre clusters - propenso a "chaining effect"

**Características:**
- No requiere inicialización aleatoria (determinístico)
- Puede capturar clusters de formas irregulares
- Más lento que K-Means en datasets grandes
- Genera una matriz de linkage reutilizable

### 3. **Comparación de Métodos**
Análisis completo que compara K-Means vs Clustering Jerárquico.

**Función:** `compare_clustering_methods()`

**Métricas Comparadas:**

| Métrica | Descripción | Mejor Valor |
|---------|-------------|-------------|
| **Silhouette Score** | Cohesión intra-cluster vs separación inter-cluster | Más cercano a 1 |
| **Calinski-Harabasz** | Ratio de dispersión entre/dentro clusters | Más alto |
| **Davies-Bouldin** | Similitud promedio entre clusters | Más bajo |
| **Adjusted Rand Index (ARI)** | Concordancia entre ambos métodos | 1 = idénticos, 0 = aleatorio |

**Salidas:**
- Tabla comparativa en consola
- CSV: `clustering_comparison.csv`
- Visualización: `clustering_comparison_metrics.png`
- Recomendación automática del mejor método

**Interpretación del ARI:**
- **0.9 - 1.0:** Muy alta concordancia - ambos métodos encuentran la misma estructura
- **0.7 - 0.9:** Alta concordancia - estructuras similares con diferencias menores
- **0.5 - 0.7:** Concordancia moderada - algunas diferencias significativas
- **0.3 - 0.5:** Concordancia baja - métodos producen agrupaciones bastante diferentes
- **< 0.3:** Muy baja concordancia - los métodos ven estructuras completamente diferentes

---

## Configuración

En el script, las siguientes constantes controlan el comportamiento:

```python
# ============================================================================
# CONFIGURACIÓN
# ============================================================================
SAMPLE_FRACTION = 0.1  # Fracción del dataset a usar (10% ~ 200k registros)
USE_HIERARCHICAL = True  # Ejecutar clustering jerárquico comparativo
HIERARCHICAL_METHOD = 'ward'  # Método de linkage: 'ward', 'complete', 'average'
MAX_DENDROGRAM_SAMPLES = 5000  # Máximo de muestras para dendrograma
```

### Modificar Configuración:

**Desactivar clustering jerárquico** (solo K-Means):
```python
USE_HIERARCHICAL = False
```

**Cambiar método de linkage:**
```python
HIERARCHICAL_METHOD = 'complete'  # o 'average', 'single'
```

**Aumentar muestras para dendrograma** (más detalle, más lento):
```python
MAX_DENDROGRAM_SAMPLES = 10000
```

**Usar más datos** (mejor calidad, más lento):
```python
SAMPLE_FRACTION = 0.25  # 25% del dataset
```

---

## Flujo de Ejecución

### Con Clustering Jerárquico Activado (USE_HIERARCHICAL = True):

1. **Preparación de datos** (igual que antes)
2. **K-Means clustering:**
   - Búsqueda de K óptimo
   - Entrenamiento con K óptimo
   - Evaluación y perfiles
   - Visualizaciones PCA/t-SNE
3. **Clustering Jerárquico:**
   - Generación de dendrograma
   - Clustering con el mismo K que K-Means
   - Evaluación con métricas
4. **Comparación:**
   - Cálculo de ARI
   - Comparación de métricas
   - Recomendación del mejor método
5. **Guardado de resultados:**
   - Modelos K-Means
   - Labels y matriz de linkage jerárquica
   - Comparaciones y visualizaciones

---

## Archivos Generados

### Modelos (`data/06_models/clustering/`):
- `kmeans_model.pkl` - Modelo K-Means entrenado
- `knn_classifier.pkl` - Clasificador para asignar nuevos pacientes
- `scaler.pkl` - StandardScaler para normalización
- `feature_names.pkl` - Nombres de features
- `hierarchical_labels.pkl` - **[NUEVO]** Labels del clustering jerárquico
- `linkage_matrix.pkl` - **[NUEVO]** Matriz de linkage para análisis adicional

### Reportes (`data/08_reporting/clustering/`):
- `dendrogram.png` - **[NUEVO]** Visualización jerárquica
- `clustering_comparison.csv` - **[NUEVO]** Tabla comparativa de métricas
- `clustering_comparison_metrics.png` - **[NUEVO]** Gráfico comparativo
- `clusters_pca.png` - Proyección PCA de K-Means
- `clusters_tsne.png` - Proyección t-SNE de K-Means
- `elbow_silhouette.png` - Método del codo y silhouette
- `cluster_profiles_YYYYMMDD_HHMMSS.csv` - Perfiles de clusters
- `metrics_YYYYMMDD_HHMMSS.json` - Métricas de clustering

---

## Interpretación de Resultados

### Caso 1: K-Means Superior
**Señales:**
- Silhouette Score más alto
- Calinski-Harabasz más alto
- Davies-Bouldin más bajo

**Interpretación:**
- Los datos tienen clusters esféricos/convexos
- K-Means es más eficiente computacionalmente
- **Recomendación:** Usar K-Means para producción

**Ventajas de K-Means:**
- Más rápido (escala a millones de registros)
- Menos memoria requerida
- Clusters bien definidos y balanceados

### Caso 2: Jerárquico Superior
**Señales:**
- Silhouette Score más alto en jerárquico
- Mejores métricas de separación
- ARI bajo (< 0.5) indica que encuentra estructura diferente

**Interpretación:**
- Los datos tienen clusters de formas irregulares
- Existe jerarquía natural en los datos
- **Recomendación:** Considerar jerárquico o explorar otros métodos (DBSCAN, GMM)

**Ventajas del Jerárquico:**
- No requiere especificar K a priori
- Dendrograma provee insights valiosos
- Mejor para clusters no-esféricos

### Caso 3: Desempeño Similar (ARI > 0.8)
**Interpretación:**
- Ambos métodos encuentran la misma estructura
- Los clusters están bien definidos
- **Recomendación:** Usar K-Means por eficiencia

---

## Casos de Uso

### 1. **Exploración Inicial**
```python
SAMPLE_FRACTION = 0.05  # 5% para exploración rápida
USE_HIERARCHICAL = True
HIERARCHICAL_METHOD = 'ward'
MAX_DENDROGRAM_SAMPLES = 3000
```
- Rápido para entender la estructura de datos
- Dendrograma ayuda a elegir K
- Comparación indica qué método explorar a fondo

### 2. **Análisis Detallado**
```python
SAMPLE_FRACTION = 0.25  # 25% para análisis robusto
USE_HIERARCHICAL = True
HIERARCHICAL_METHOD = 'ward'
MAX_DENDROGRAM_SAMPLES = 10000
```
- Resultados más confiables
- Comparación más precisa
- Dendrograma más detallado

### 3. **Producción (Solo K-Means)**
```python
SAMPLE_FRACTION = 0.1  # Según necesidad
USE_HIERARCHICAL = False  # Desactivar comparación
```
- Máxima velocidad
- Solo el método seleccionado tras análisis

### 4. **Comparación de Métodos de Linkage**
Ejecutar el script múltiples veces con diferentes métodos:
```python
HIERARCHICAL_METHOD = 'ward'      # Ejecución 1
HIERARCHICAL_METHOD = 'complete'  # Ejecución 2
HIERARCHICAL_METHOD = 'average'   # Ejecución 3
```
- Comparar qué método de linkage funciona mejor
- Analizar dendrogramas para cada método

---

## Consideraciones de Performance

### Complejidad Computacional:

| Método | Tiempo | Memoria | Escalabilidad |
|--------|--------|---------|---------------|
| K-Means | O(n * k * i * d) | O(n * d) | Excelente |
| Jerárquico (ward) | O(n² * d) | O(n²) | Limitada |

**n** = registros, **k** = clusters, **i** = iteraciones, **d** = dimensiones

### Recomendaciones:

**Dataset < 100k registros:**
- Usar jerárquico completo sin restricciones
- Dendrograma con todos los datos

**Dataset 100k - 500k:**
- Usar SAMPLE_FRACTION = 0.1-0.25
- Dendrograma con MAX_DENDROGRAM_SAMPLES = 5000-10000

**Dataset > 500k:**
- Usar SAMPLE_FRACTION = 0.05-0.1
- Dendrograma con MAX_DENDROGRAM_SAMPLES = 3000-5000
- Considerar solo K-Means para producción

---

## Limitaciones del Clustering Jerárquico

1. **Complejidad O(n²):** No escala bien a millones de registros
2. **Memoria:** Requiere almacenar matriz de distancias
3. **No iterativo:** Una vez creado el dendrograma, no se puede ajustar
4. **Sensible a outliers:** Especialmente con linkage 'single'
5. **Irreversible:** No se pueden deshacer fusiones de clusters

---

## Cuándo Usar Cada Método

### Usar K-Means cuando:
- Dataset > 500k registros
- Se requiere velocidad y escalabilidad
- Los clusters son aproximadamente esféricos
- Se conoce aproximadamente el número de clusters
- Se necesita re-entrenar frecuentemente

### Usar Clustering Jerárquico cuando:
- Dataset < 100k registros (o usar muestreo)
- Se necesita entender la jerarquía de los datos
- Los clusters tienen formas irregulares
- No se conoce el número óptimo de clusters
- El dendrograma provee valor de negocio

### Usar Ambos (Comparación) cuando:
- Exploración inicial de datos
- Validación de resultados de K-Means
- Investigación de estructuras alternativas
- Presentación de resultados (dendrograma comunica bien)

---

## Ejecución

```bash
cd /home/user/Escritorio/heart-ml
python scripts/run_clustering_modeling.py
```

El script mostrará:
1. Configuración actual
2. Proceso de K-Means (como antes)
3. **[NUEVO]** Generación de dendrograma
4. **[NUEVO]** Clustering jerárquico
5. **[NUEVO]** Comparación de métodos con recomendación
6. Resumen final con archivos generados

---

## Ejemplo de Salida

```
================================================================================
COMPARACIÓN: K-MEANS VS CLUSTERING JERÁRQUICO
================================================================================

TABLA COMPARATIVA DE MÉTRICAS
================================================================================

               Métrica  K-Means  Jerárquico        Mejor
      Silhouette Score   0.3245      0.3512   Jerárquico
    Calinski-Harabasz  4523.12     4891.34   Jerárquico
        Davies-Bouldin   0.8932      0.8456   Jerárquico
  Adjusted Rand Index        -           -       0.7234

Interpretación del Adjusted Rand Index (ARI):
  ARI = 0.7234
  Alta concordancia - los métodos encuentran estructuras similares

================================================================================
RECOMENDACIÓN
================================================================================

✓ Clustering Jerárquico muestra mejor desempeño en las métricas de calidad.
  Ventajas del Jerárquico:
  - No requiere especificar K a priori
  - Mejor para clusters de formas irregulares
  - Dendrograma provee insight visual de la estructura

✓ Comparación guardada: data/08_reporting/clustering/clustering_comparison.csv
```

---

## Contacto y Soporte

Para preguntas sobre el clustering jerárquico o interpretación de resultados, revisar:
1. Este documento
2. Código fuente con comentarios en `run_clustering_modeling.py`
3. Visualizaciones generadas en `data/08_reporting/clustering/`

---

**Versión:** 1.0
**Fecha:** 2025-11-20
**Autor:** Sistema de Data Engineering - Heart ML Project
