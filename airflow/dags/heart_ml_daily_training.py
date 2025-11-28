# -*- coding: utf-8 -*-
"""
================================================================================
DAG DE AIRFLOW: HEART-ML ENTRENAMIENTO DIARIO
================================================================================

Pipeline completo de MLOps para prediccion de enfermedades cardiovasculares
siguiendo la metodologia CRISP-DM.

Autor: Equipo MLOps Heart-ML
Fecha: 2025-01-01
Version: 1.0.0

Este DAG orquesta los 7 pipelines de Kedro que implementan el flujo completo
desde el entendimiento del negocio hasta el despliegue de modelos.

Pipelines incluidos:
1. Business Understanding: Definicion de objetivos y requisitos
2. Data Understanding & EDA: Analisis exploratorio de datos
3. Data Preparation: Limpieza y preparacion de datos cardiovasculares
4. Modeling Supervised: Modelos de regresion y clasificacion
5. Modeling Clustering: Segmentacion de pacientes con K-Means
6. Evaluation: Evaluacion de modelos con metricas clave
7. Reporting & Deployment: Generacion de reportes y despliegue

================================================================================
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator

# ============================================================================
# CONFIGURACION DE ARGUMENTOS POR DEFECTO
# ============================================================================

default_args = {
    # Propietario del DAG
    'owner': 'equipo-mlops-health',

    # No depender de ejecuciones previas
    'depends_on_past': False,

    # Configuracion de notificaciones por email
    'email_on_failure': False,
    'email_on_retry': False,
    'email': ['mlops-team@heartml.com'],

    # Configuracion de reintentos
    'retries': 1,
    'retry_delay': timedelta(minutes=5),

    # Tiempo maximo de ejecucion por tarea (2 horas)
    'execution_timeout': timedelta(hours=2),
}

# ============================================================================
# DEFINICION DEL DAG
# ============================================================================

with DAG(
    # Identificador unico del DAG
    dag_id='heart_ml_daily_training',

    # Argumentos por defecto
    default_args=default_args,

    # Descripcion del DAG
    description='Pipeline MLOps completo para prediccion de enfermedades cardiovasculares (CRISP-DM)',

    # Programacion: ejecutar diariamente a las 2 AM
    schedule_interval='0 2 * * *',  # Cron: 2:00 AM todos los dias

    # Fecha de inicio
    start_date=datetime(2025, 1, 1),

    # No ejecutar para fechas pasadas
    catchup=False,

    # Etiquetas para organizacion
    tags=['mlops', 'healthcare', 'cardiovascular', 'kedro', 'crisp-dm', 'machine-learning'],

    # Documentacion del DAG
    doc_md=__doc__,

) as dag:

    # ========================================================================
    # FASE 1: ENTENDIMIENTO DEL NEGOCIO (CRISP-DM)
    # ========================================================================

    business_understanding = BashOperator(
        task_id='business_understanding',
        bash_command='cd /opt/airflow/kedro/heart-ml && kedro run --pipeline=business_understanding',
        doc_md="""
        ### Entendimiento del Negocio

        **Objetivo**: Definir objetivos del proyecto y requisitos del negocio.

        **Actividades**:
        - Definicion de objetivos de ML para salud cardiovascular
        - Identificacion de metricas de exito
        - Evaluacion de recursos disponibles
        - Analisis de riesgos y beneficios

        **Salidas**:
        - Documento de objetivos del proyecto
        - Definicion de criterios de exito
        """,
    )

    # ========================================================================
    # FASE 2: ENTENDIMIENTO DE DATOS Y EDA (CRISP-DM)
    # ========================================================================

    data_understanding_eda = BashOperator(
        task_id='data_understanding_eda',
        bash_command='cd /opt/airflow/kedro/heart-ml && kedro run --pipeline=data_understanding_eda',
        doc_md="""
        ### Entendimiento de Datos y Analisis Exploratorio (EDA)

        **Objetivo**: Explorar y comprender los datos cardiovasculares disponibles.

        **Actividades**:
        - Carga inicial de 3-4 archivos CSV de salud
        - Analisis estadistico descriptivo
        - Visualizacion de distribuciones
        - Deteccion de valores atipicos y missing
        - Analisis de correlaciones
        - Identificacion de patrones iniciales

        **Salidas**:
        - Reporte de EDA en HTML
        - Graficos y visualizaciones
        - Resumen de calidad de datos
        """,
    )

    # ========================================================================
    # FASE 3: PREPARACION DE DATOS (CRISP-DM)
    # ========================================================================

    data_preparation_cardio = BashOperator(
        task_id='data_preparation_cardio',
        bash_command='cd /opt/airflow/kedro/heart-ml && kedro run --pipeline=data_preparation_cardio',
        doc_md="""
        ### Preparacion de Datos Cardiovasculares

        **Objetivo**: Limpiar y preparar datos para modelado.

        **Actividades**:
        - Fusion de 3-4 CSVs de pacientes, mediciones clinicas, factores de estilo de vida
        - Limpieza de datos inconsistentes
        - Imputacion de valores faltantes
        - Codificacion de variables categoricas
        - Normalizacion/estandarizacion de features
        - Ingenieria de caracteristicas
        - Division train/test/validation

        **Salidas**:
        - Dataset maestro unificado (cardio_master)
        - Conjuntos de entrenamiento y prueba
        - Features preparados para modelado
        """,
    )

    # ========================================================================
    # FASE 4A: MODELADO SUPERVISADO (CRISP-DM)
    # ========================================================================

    modeling_supervised = BashOperator(
        task_id='modeling_supervised',
        bash_command='cd /opt/airflow/kedro/heart-ml && kedro run --pipeline=modeling_supervised',
        doc_md="""
        ### Modelado Supervisado: Regresion y Clasificacion

        **Objetivo**: Entrenar modelos predictivos para riesgo cardiovascular.

        **Modelos de Regresion**:
        - Prediccion de score de riesgo cardiovascular
        - Algoritmos: Random Forest, Gradient Boosting, Regresion Lineal

        **Modelos de Clasificacion**:
        - Prediccion de presencia/ausencia de enfermedad cardiovascular
        - Algoritmos: Random Forest, Gradient Boosting, Regresion Logistica, KNN

        **Actividades**:
        - Entrenamiento de modelos
        - Ajuste de hiperparametros
        - Validacion cruzada
        - Seleccion de mejores modelos

        **Salidas**:
        - Modelos entrenados (.pkl)
        - Predicciones sobre conjunto de prueba
        - Feature importance
        """,
    )

    # ========================================================================
    # FASE 4B: MODELADO NO SUPERVISADO - CLUSTERING (CRISP-DM)
    # ========================================================================

    modeling_clustering = BashOperator(
        task_id='modeling_clustering',
        bash_command='cd /opt/airflow/kedro/heart-ml && kedro run --pipeline=modeling_clustering',
        doc_md="""
        ### Modelado No Supervisado: Clustering K-Means

        **Objetivo**: Segmentar pacientes en grupos de riesgo similares.

        **Algoritmo**: K-Means Clustering

        **Actividades**:
        - Seleccion de features para clustering
        - Determinacion del numero optimo de clusters (metodo del codo)
        - Entrenamiento de modelo K-Means
        - Asignacion de pacientes a clusters
        - Caracterizacion de cada cluster

        **Salidas**:
        - Modelo de clustering entrenado
        - Asignaciones de cluster por paciente
        - Perfiles de cada cluster
        """,
    )

    # ========================================================================
    # FASE 5: EVALUACION DE MODELOS (CRISP-DM)
    # ========================================================================

    evaluation = BashOperator(
        task_id='evaluation',
        bash_command='cd /opt/airflow/kedro/heart-ml && kedro run --pipeline=evaluation',
        doc_md="""
        ### Evaluacion de Modelos

        **Objetivo**: Evaluar rendimiento de todos los modelos entrenados.

        **Metricas de Regresion**:
        - MAE (Mean Absolute Error)
        - MSE (Mean Squared Error)
        - RMSE (Root Mean Squared Error)
        - R² (Coeficiente de determinacion)

        **Metricas de Clasificacion**:
        - Accuracy (Exactitud)
        - Precision
        - Recall (Sensibilidad)
        - F1-Score
        - ROC-AUC
        - Matriz de confusion

        **Metricas de Clustering**:
        - Silhouette Score
        - Calinski-Harabasz Score
        - Davies-Bouldin Score

        **Salidas**:
        - Archivos JSON con metricas
        - Graficos de evaluacion (ROC, confusion matrix, etc.)
        - Comparacion de modelos
        """,
    )

    # ========================================================================
    # FASE 6: REPORTES Y DESPLIEGUE (CRISP-DM)
    # ========================================================================

    reporting_deployment = BashOperator(
        task_id='reporting_deployment',
        bash_command='cd /opt/airflow/kedro/heart-ml && kedro run --pipeline=reporting_deployment',
        doc_md="""
        ### Reportes y Despliegue

        **Objetivo**: Generar reportes finales y preparar modelos para produccion.

        **Actividades**:
        - Generacion de reporte ejecutivo en HTML
        - Compilacion de metricas finales
        - Documentacion de modelos seleccionados
        - Preparacion de artefactos de despliegue
        - Versionado de modelos con DVC
        - Exportacion de modelos para API

        **Salidas**:
        - Reporte ejecutivo HTML/PDF
        - Dashboard de metricas
        - Modelos listos para produccion
        - Documentacion tecnica
        """,
    )

    # ========================================================================
    # DEFINICION DE DEPENDENCIAS (FLUJO CRISP-DM)
    # ========================================================================

    # Flujo secuencial principal
    business_understanding >> data_understanding_eda >> data_preparation_cardio

    # Modelado en paralelo (supervisado y clustering pueden ejecutarse simultaneamente)
    data_preparation_cardio >> [modeling_supervised, modeling_clustering]

    # Evaluacion despues de ambos modelados
    [modeling_supervised, modeling_clustering] >> evaluation

    # Reporting final
    evaluation >> reporting_deployment

# ============================================================================
# NOTAS ADICIONALES
# ============================================================================

"""
CONFIGURACION REQUERIDA:

1. Variables de Airflow (Admin > Variables):
   - heart_ml_env: Entorno de ejecucion (local/dev/prod)
   - heart_ml_dvc_remote: URL del storage remoto de DVC

2. Conexiones de Airflow (Admin > Connections):
   - heart_ml_kedro: Conexion al servicio Kedro

3. Permisos:
   - El worker de Airflow debe tener acceso al proyecto Kedro
   - El directorio /opt/airflow/kedro/heart-ml debe estar montado correctamente

MONITOREO:

- Revisar logs en Airflow UI para cada tarea
- Verificar metricas en Kedro-Viz: http://localhost:4141
- Consultar reportes generados en data/08_reporting/

ALERTAS:

- Configurar notificaciones por email en caso de fallos
- Implementar alertas de Slack para pipeline completo
- Monitorear tiempo de ejecucion de cada fase

FRECUENCIA DE EJECUCION:

El DAG esta configurado para ejecutarse diariamente a las 2 AM.
Para cambiar la frecuencia, modificar el parametro schedule_interval.

Ejemplos:
- Cada hora: '@hourly' o '0 * * * *'
- Cada semana: '@weekly' o '0 0 * * 0'
- Manualmente: None (solo ejecucion manual)
"""
