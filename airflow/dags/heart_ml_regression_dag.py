"""
DAG de Apache Airflow para pipeline de regresión de variables cardiovasculares.

Este DAG ejecuta el pipeline completo de Kedro para modelado de regresión:
1. Preparación de datos desde dataset primario
2. Muestreo y feature engineering
3. División en train/test
4. Detección y manejo de outliers
5. Entrenamiento de 3 modelos (KNN, Ridge, Random Forest)
6. Evaluación con métricas completas (RMSE, MAE, R², MAPE)
7. Generación de visualizaciones (scatter, residuos, diagnósticos)
8. Guardado de modelos y métricas

Variables objetivo soportadas:
- systolic_bp (presión arterial sistólica)
- diastolic_bp (presión arterial diastólica)
- bmi (índice de masa corporal)

Configuración:
- Schedule: Diario a las 3:00 AM
- Retries: 2 intentos con 5 minutos de espera
- Timeout: 3 horas por tarea
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago

# Configuración por defecto para todas las tareas
default_args = {
    'owner': 'heart-ml-team',
    'depends_on_past': False,
    'email': ['data-science@example.com'],
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
    'execution_timeout': timedelta(hours=3),
}

# Definición del DAG
dag = DAG(
    'heart_ml_regression_pipeline',
    default_args=default_args,
    description='Pipeline de regresión para predicción de variables cardiovasculares usando Kedro',
    schedule_interval='0 3 * * *',  # Diario a las 3:00 AM
    start_date=days_ago(1),
    catchup=False,
    tags=['machine-learning', 'regression', 'health', 'kedro'],
    max_active_runs=1,
)

# Ruta base del proyecto (ajustar según tu configuración de Docker)
PROJECT_PATH = '/opt/airflow/kedro/heart-ml'
VENV_PATH = '/opt/airflow/.venv'

# Comando base para ejecutar Kedro
KEDRO_BASE_CMD = f"cd {PROJECT_PATH}"


# ============================================================================
# TAREA 1: Verificar disponibilidad de datos primarios
# ============================================================================
check_data_availability = BashOperator(
    task_id='check_primary_dataset',
    bash_command=f"""
    {KEDRO_BASE_CMD} && \
    python -c "
from pathlib import Path
import sys
data_path = Path('{PROJECT_PATH}/data/03_primary/primary_dataset.parquet')
if not data_path.exists():
    print(f'ERROR: Dataset primario no encontrado en {{data_path}}')
    sys.exit(1)
print(f'Dataset primario encontrado: {{data_path}}')
print(f'Tamaño: {{data_path.stat().st_size / (1024**2):.2f}} MB')
"
    """,
    dag=dag,
)


# ============================================================================
# TAREA 2: Limpiar datos intermedios anteriores (opcional)
# ============================================================================
clean_intermediate_data = BashOperator(
    task_id='clean_intermediate_data',
    bash_command=f"""
    echo "Limpiando datos intermedios de ejecución anterior..."
    rm -rf {PROJECT_PATH}/data/04_feature/regression_primary_*
    rm -rf {PROJECT_PATH}/data/04_feature/regression_features_*
    rm -rf {PROJECT_PATH}/data/05_model_input/regression_X_train_*
    rm -rf {PROJECT_PATH}/data/05_model_input/regression_y_train_*
    echo "Limpieza completada"
    """,
    dag=dag,
)


# ============================================================================
# TAREA 3: Ejecutar pipeline completo de Kedro
# ============================================================================
run_kedro_pipeline = BashOperator(
    task_id='run_regression_pipeline',
    bash_command=f"""
    {KEDRO_BASE_CMD} && \
    mkdir -p {PROJECT_PATH}/logs && \
    kedro run --pipeline modeling_regression 2>&1 | tee {PROJECT_PATH}/logs/kedro_regression_$(date +%Y%m%d_%H%M%S).log
    exit ${{PIPESTATUS[0]}}
    """,
    dag=dag,
)


# ============================================================================
# TAREA 4: Ejecutar nodos específicos en paralelo (alternativa)
# ============================================================================
# Si prefieres ejecutar nodos específicos, puedes usar estas tareas:

run_data_preparation = BashOperator(
    task_id='run_data_preparation',
    bash_command=f"""
    {KEDRO_BASE_CMD} && \
    mkdir -p {PROJECT_PATH}/logs && \
    kedro run --pipeline modeling_regression --tags data_prep 2>&1 | tee {PROJECT_PATH}/logs/kedro_regression_data_prep_$(date +%Y%m%d_%H%M%S).log
    exit ${{PIPESTATUS[0]}}
    """,
    dag=dag,
)

run_outlier_handling = BashOperator(
    task_id='run_outlier_handling',
    bash_command=f"""
    {KEDRO_BASE_CMD} && \
    mkdir -p {PROJECT_PATH}/logs && \
    kedro run --pipeline modeling_regression --tags outliers 2>&1 | tee {PROJECT_PATH}/logs/kedro_regression_outliers_$(date +%Y%m%d_%H%M%S).log
    exit ${{PIPESTATUS[0]}}
    """,
    dag=dag,
)

run_model_training = BashOperator(
    task_id='run_model_training',
    bash_command=f"""
    {KEDRO_BASE_CMD} && \
    mkdir -p {PROJECT_PATH}/logs && \
    kedro run --pipeline modeling_regression --tags training 2>&1 | tee {PROJECT_PATH}/logs/kedro_regression_training_$(date +%Y%m%d_%H%M%S).log
    exit ${{PIPESTATUS[0]}}
    """,
    dag=dag,
)

run_model_evaluation = BashOperator(
    task_id='run_model_evaluation',
    bash_command=f"""
    {KEDRO_BASE_CMD} && \
    mkdir -p {PROJECT_PATH}/logs && \
    kedro run --pipeline modeling_regression --tags evaluation 2>&1 | tee {PROJECT_PATH}/logs/kedro_regression_evaluation_$(date +%Y%m%d_%H%M%S).log
    exit ${{PIPESTATUS[0]}}
    """,
    dag=dag,
)

run_visualization = BashOperator(
    task_id='run_visualization',
    bash_command=f"""
    {KEDRO_BASE_CMD} && \
    mkdir -p {PROJECT_PATH}/logs && \
    kedro run --pipeline modeling_regression --tags visualization 2>&1 | tee {PROJECT_PATH}/logs/kedro_regression_visualization_$(date +%Y%m%d_%H%M%S).log
    exit ${{PIPESTATUS[0]}}
    """,
    dag=dag,
)


# ============================================================================
# TAREA 5: Validar salidas del pipeline
# ============================================================================
validate_outputs = BashOperator(
    task_id='validate_model_outputs',
    bash_command=f"""
    {KEDRO_BASE_CMD} && \
    python -c "
from pathlib import Path
import sys

# Verificar que los modelos fueron creados
models_base = Path('{PROJECT_PATH}/data/06_models/regression')
if not models_base.exists():
    print(f'ERROR: Directorio de modelos no encontrado: {{models_base}}')
    sys.exit(1)

# Buscar subdirectorios para cada target (systolic_bp, diastolic_bp, bmi)
target_dirs = list(models_base.iterdir())
if not target_dirs:
    print('ERROR: No se encontraron directorios de modelos para ningún target')
    sys.exit(1)

print(f'Directorios de modelos encontrados: {{[d.name for d in target_dirs]}}')

# Verificar modelos en cada directorio
expected_models = ['knn.pkl', 'ridge.pkl', 'random_forest.pkl', 'feature_names.pkl']
for target_dir in target_dirs:
    if target_dir.is_dir():
        print(f'\\nValidando modelos para target: {{target_dir.name}}')
        for model_file in expected_models:
            model_path = target_dir / model_file
            if not model_path.exists():
                print(f'  WARNING: Modelo faltante: {{model_file}}')
            else:
                print(f'  ✓ {{model_file}} ({{model_path.stat().st_size / 1024:.1f}} KB)')

print('\\nValidación de modelos completada')

# Verificar métricas
metrics_dir = Path('{PROJECT_PATH}/data/08_reporting/regression')
if not metrics_dir.exists():
    print(f'ERROR: Directorio de métricas no encontrado: {{metrics_dir}}')
    sys.exit(1)

metrics_files = list(metrics_dir.glob('**/*.json'))
if not metrics_files:
    print('WARNING: No se encontraron archivos de métricas')
else:
    print(f'\\nArchivos de métricas encontrados: {{len(metrics_files)}}')
    for mf in metrics_files:
        print(f'  - {{mf.name}}')

print('\\nValidación completada exitosamente')
"
    """,
    dag=dag,
)


# ============================================================================
# TAREA 6: Generar reporte de ejecución
# ============================================================================
def generate_execution_report(**context):
    """Genera un reporte resumido de la ejecución del pipeline de regresión."""
    from pathlib import Path
    import json
    from datetime import datetime

    report_path = Path(f"{PROJECT_PATH}/data/08_reporting/regression")

    # Buscar archivos de métricas más recientes
    metrics_files = list(report_path.glob("**/*.json"))
    if not metrics_files:
        print("No se encontraron archivos de métricas")
        return

    # Ordenar por fecha de modificación y tomar el más reciente
    latest_metrics_file = max(metrics_files, key=lambda p: p.stat().st_mtime)

    with open(latest_metrics_file, 'r') as f:
        metrics_data = json.load(f)

    # Detectar si es una lista de métricas o un diccionario
    if isinstance(metrics_data, list):
        metrics = metrics_data
    else:
        # Si es un diccionario, intentar extraer la lista de métricas
        metrics = metrics_data.get('metrics', [metrics_data])

    # Extraer target del nombre del archivo (formato: metrics_{target}_{timestamp}.json)
    target_variable = latest_metrics_file.stem.split('_')[1] if '_' in latest_metrics_file.stem else 'desconocido'

    # Generar reporte
    report = f"""
    ========================================================================
    REPORTE DE EJECUCIÓN - PIPELINE DE REGRESIÓN
    ========================================================================

    Fecha de ejecución: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    DAG ID: {context['dag'].dag_id}
    Run ID: {context['run_id']}
    Variable objetivo: {target_variable}

    MODELOS ENTRENADOS:
    -------------------
    """

    for model_metrics in metrics:
        model_name = model_metrics.get('model_name', 'Desconocido')
        test_metrics = model_metrics.get('test', {})

        report += f"""
    {model_name}:
      - RMSE:  {test_metrics.get('rmse', 0):.4f}
      - MAE:   {test_metrics.get('mae', 0):.4f}
      - R²:    {test_metrics.get('r2', 0):.4f}
      - MAPE:  {test_metrics.get('mape', 0):.2f}%
    """

    # Identificar mejor modelo (basado en R²)
    best_model = max(metrics, key=lambda x: x.get('test', {}).get('r2', 0))
    report += f"""

    MEJOR MODELO: {best_model.get('model_name')}
    R²:   {best_model.get('test', {}).get('r2', 0):.4f}
    RMSE: {best_model.get('test', {}).get('rmse', 0):.4f}
    MAE:  {best_model.get('test', {}).get('mae', 0):.4f}

    INTERPRETACIÓN:
    ---------------
    """

    # Interpretación de R²
    r2_score = best_model.get('test', {}).get('r2', 0)
    if r2_score > 0.7:
        interpretation = "Excelente ajuste - El modelo explica >70% de la varianza"
    elif r2_score > 0.5:
        interpretation = "Buen ajuste - El modelo tiene capacidad predictiva aceptable"
    elif r2_score > 0.3:
        interpretation = "Ajuste moderado - Considerar más features o modelos complejos"
    else:
        interpretation = "Ajuste pobre - El modelo requiere mejoras significativas"

    report += f"""    {interpretation}

    UBICACIÓN DE ARTEFACTOS:
    ------------------------
    - Modelos: {PROJECT_PATH}/data/06_models/regression/{target_variable}/
    - Métricas: {PROJECT_PATH}/data/08_reporting/regression/
    - Visualizaciones: {PROJECT_PATH}/data/08_reporting/regression/

    ========================================================================
    """

    print(report)

    # Guardar reporte
    report_file = report_path / f"execution_report_{context['ds_nodash']}.txt"
    with open(report_file, 'w') as f:
        f.write(report)

    print(f"Reporte guardado en: {report_file}")


generate_report = PythonOperator(
    task_id='generate_execution_report',
    python_callable=generate_execution_report,
    provide_context=True,
    dag=dag,
)


# ============================================================================
# TAREA 7: Notificar finalización (opcional)
# ============================================================================
send_completion_notification = BashOperator(
    task_id='send_completion_notification',
    bash_command="""
    echo "Pipeline de regresión completado exitosamente"
    echo "Timestamp: $(date)"
    # Aquí podrías agregar integración con Slack, Teams, email, etc.
    """,
    dag=dag,
)


# ============================================================================
# DEFINICIÓN DEL FLUJO DEL DAG
# ============================================================================

# Opción 1: Ejecutar pipeline completo en una sola tarea
# -------------------------------------------------------
# check_data_availability >> clean_intermediate_data >> run_kedro_pipeline >> validate_outputs >> generate_report >> send_completion_notification

# Opción 2: Ejecutar nodos específicos con más control
# -----------------------------------------------------
check_data_availability >> clean_intermediate_data >> run_data_preparation
run_data_preparation >> run_outlier_handling
run_outlier_handling >> run_model_training
run_model_training >> run_model_evaluation
run_model_evaluation >> run_visualization
run_visualization >> validate_outputs
validate_outputs >> generate_report >> send_completion_notification
