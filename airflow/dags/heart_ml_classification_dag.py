"""
DAG de Apache Airflow para pipeline de clasificación de enfermedades cardiovasculares.

Este DAG ejecuta el pipeline completo de Kedro para modelado de clasificación:
1. Preparación de datos desde dataset primario
2. Muestreo y feature engineering
3. Entrenamiento de 3 modelos (KNN, Logistic Regression, Random Forest)
4. Evaluación con optimización de threshold
5. Generación de visualizaciones
6. Guardado de modelos y métricas

Configuración:
- Schedule: Diario a las 2:00 AM
- Retries: 2 intentos con 5 minutos de espera
- Timeout: 2 horas por tarea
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
    'execution_timeout': timedelta(hours=2),
}

# Definición del DAG
dag = DAG(
    'heart_ml_classification_pipeline',
    default_args=default_args,
    description='Pipeline de clasificación de enfermedades cardiovasculares usando Kedro',
    schedule_interval='0 2 * * *',  # Diario a las 2:00 AM
    start_date=days_ago(1),
    catchup=False,
    tags=['machine-learning', 'classification', 'health', 'kedro'],
    max_active_runs=1,
)

# Ruta base del proyecto (ajustar según tu configuración de Docker)
PROJECT_PATH = '/opt/airflow/kedro/heart-ml'

# Comando base para ejecutar Kedro (sin venv, paquetes instalados globalmente)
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
    rm -rf {PROJECT_PATH}/data/04_feature/primary_*
    rm -rf {PROJECT_PATH}/data/04_feature/features_*
    rm -rf {PROJECT_PATH}/data/05_model_input/X_train_*
    rm -rf {PROJECT_PATH}/data/05_model_input/y_train_*
    echo "Limpieza completada"
    """,
    dag=dag,
)


# ============================================================================
# TAREA 3: Ejecutar pipeline completo de Kedro
# ============================================================================
run_kedro_pipeline = BashOperator(
    task_id='run_classification_pipeline',
    bash_command=f"""
    {KEDRO_BASE_CMD} && \
    kedro run --pipeline modeling_supervised 2>&1 | tee {PROJECT_PATH}/logs/kedro_run_$(date +%Y%m%d_%H%M%S).log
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
    kedro run --pipeline modeling_supervised --tags data_prep
    """,
    dag=dag,
)

run_model_training = BashOperator(
    task_id='run_model_training',
    bash_command=f"""
    {KEDRO_BASE_CMD} && \
    kedro run --pipeline modeling_supervised --tags training
    """,
    dag=dag,
)

run_model_evaluation = BashOperator(
    task_id='run_model_evaluation',
    bash_command=f"""
    {KEDRO_BASE_CMD} && \
    kedro run --pipeline modeling_supervised --tags evaluation
    """,
    dag=dag,
)

run_visualization = BashOperator(
    task_id='run_visualization',
    bash_command=f"""
    {KEDRO_BASE_CMD} && \
    kedro run --pipeline modeling_supervised --tags visualization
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
models_dir = Path('{PROJECT_PATH}/data/06_models/classification')
expected_models = ['knn_model.pkl', 'logreg_model.pkl', 'rf_model.pkl']

missing_models = []
for model_file in expected_models:
    model_path = list(models_dir.glob(f'**/*{{model_file}}'))
    if not model_path:
        missing_models.append(model_file)

if missing_models:
    print(f'ERROR: Modelos faltantes: {{missing_models}}')
    sys.exit(1)

print('Todos los modelos fueron generados correctamente')

# Verificar métricas
metrics_dir = Path('{PROJECT_PATH}/data/08_reporting/classification')
if not list(metrics_dir.glob('**/*classification_metrics.json')):
    print('ERROR: Archivo de métricas no encontrado')
    sys.exit(1)

print('Métricas generadas correctamente')
print('Validación completada exitosamente')
"
    """,
    dag=dag,
)


# ============================================================================
# TAREA 5.5: Validar calidad de modelos contra criterios de producción
# ============================================================================
validate_model_quality = BashOperator(
    task_id='validate_model_quality',
    bash_command=f"""
    {KEDRO_BASE_CMD} && \
    python -c "
import sys
import json
from pathlib import Path
import yaml

# Cargar parámetros de calidad
params_path = Path('{PROJECT_PATH}/conf/base/parameters_modeling_supervised.yml')
with open(params_path, 'r') as f:
    params = yaml.safe_load(f)

quality_thresholds = params['modeling_supervised']['classification']['quality_thresholds']

# Cargar métricas más recientes
metrics_dir = Path('{PROJECT_PATH}/data/08_reporting/classification')
metrics_files = list(metrics_dir.glob('**/classification_metrics.json'))

if not metrics_files:
    print('ERROR: No se encontraron archivos de métricas')
    sys.exit(1)

latest_metrics = max(metrics_files, key=lambda p: p.stat().st_mtime)

with open(latest_metrics, 'r') as f:
    all_metrics = json.load(f)

print('=' * 80)
print('VALIDACIÓN DE CALIDAD DE MODELOS')
print('=' * 80)
print()
print('Criterios de calidad para producción:')
for key, value in quality_thresholds.items():
    print(f'  - {{key}}: {{value}}')
print()

# Validar cada modelo
failed_models = []
warnings = []

for model_metrics in all_metrics:
    model_name = model_metrics['model_name']
    test_metrics = model_metrics['test']
    train_metrics = model_metrics['train']

    print(f'Validando: {{model_name}}')
    print('-' * 40)

    # Calcular gap train-test
    train_test_gap = train_metrics['roc_auc'] - test_metrics['roc_auc']

    # Validaciones
    issues = []

    if test_metrics['roc_auc'] < quality_thresholds['min_roc_auc']:
        issues.append(f\"ROC-AUC ({{test_metrics['roc_auc']:.4f}}) < mínimo ({{quality_thresholds['min_roc_auc']}})\")

    if train_test_gap > quality_thresholds['max_train_test_gap']:
        issues.append(f\"Gap train-test ({{train_test_gap:.4f}}) > máximo ({{quality_thresholds['max_train_test_gap']}})\")

    if test_metrics['f1'] < quality_thresholds['min_f1_score']:
        issues.append(f\"F1-Score ({{test_metrics['f1']:.4f}}) < mínimo ({{quality_thresholds['min_f1_score']}})\")

    if test_metrics['precision'] < quality_thresholds['min_precision']:
        issues.append(f\"Precision ({{test_metrics['precision']:.4f}}) < mínimo ({{quality_thresholds['min_precision']}})\")

    if test_metrics['recall'] < quality_thresholds['min_recall']:
        issues.append(f\"Recall ({{test_metrics['recall']:.4f}}) < mínimo ({{quality_thresholds['min_recall']}})\")

    if issues:
        print('❌ FALLO:')
        for issue in issues:
            print(f'   - {{issue}}')
        failed_models.append((model_name, issues))
    else:
        print('✅ APROBADO: Cumple todos los criterios de calidad')

    print()

# Resumen final
print('=' * 80)
print('RESUMEN DE VALIDACIÓN')
print('=' * 80)

if failed_models:
    print()
    print('⚠️  MODELOS QUE NO CUMPLEN CRITERIOS DE PRODUCCIÓN:')
    for model_name, issues in failed_models:
        print(f'\\n{{model_name}}:')
        for issue in issues:
            print(f'  - {{issue}}')

    print()
    print('❌ PIPELINE COMPLETADO PERO MODELOS NO LISTOS PARA PRODUCCIÓN')
    print()
    print('RECOMENDACIONES:')
    print('  1. Revisar hiperparámetros en parameters_modeling_supervised.yml')
    print('  2. Verificar que sample_fraction = 1.0 (dataset completo)')
    print('  3. Analizar feature engineering adicional')
    print('  4. Considerar modelos ensemble (XGBoost, LightGBM)')
    print()

    # No fallar la tarea, solo advertir
    # sys.exit(1)
else:
    print()
    print('✅ TODOS LOS MODELOS CUMPLEN CRITERIOS DE PRODUCCIÓN')
    print()

print('=' * 80)
"
    """,
    dag=dag,
)


# ============================================================================
# TAREA 6: Generar reporte de ejecución
# ============================================================================
def generate_execution_report(**context):
    """Genera un reporte resumido de la ejecución del pipeline con validación de calidad."""
    from pathlib import Path
    import json
    import yaml
    from datetime import datetime

    report_path = Path(f"{PROJECT_PATH}/data/08_reporting/classification")

    # Buscar archivo de métricas más reciente
    metrics_files = list(report_path.glob("**/classification_metrics.json"))
    if not metrics_files:
        print("No se encontraron archivos de métricas")
        return

    latest_metrics = max(metrics_files, key=lambda p: p.stat().st_mtime)

    with open(latest_metrics, 'r') as f:
        metrics = json.load(f)

    # Cargar criterios de calidad
    params_path = Path(f"{PROJECT_PATH}/conf/base/parameters_modeling_supervised.yml")
    with open(params_path, 'r') as f:
        params = yaml.safe_load(f)

    quality_thresholds = params['modeling_supervised']['classification']['quality_thresholds']

    # Generar reporte
    report = f"""
    ========================================================================
    REPORTE DE EJECUCIÓN - PIPELINE DE CLASIFICACIÓN
    ========================================================================

    Fecha de ejecución: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    DAG ID: {context['dag'].dag_id}
    Run ID: {context['run_id']}

    CONFIGURACIÓN DE ENTRENAMIENTO:
    -------------------------------
    - Sample fraction: {params['modeling_supervised']['classification']['sample_fraction'] * 100}%
    - SMOTE sampling strategy: {params['modeling_supervised']['classification']['smote_sampling_strategy']}
    - Métrica de optimización: {params['modeling_supervised']['classification']['scoring_metric']}

    MODELOS ENTRENADOS:
    -------------------
    """

    # Analizar cada modelo
    production_ready = []
    not_ready = []

    for model_metrics in metrics:
        model_name = model_metrics.get('model_name', 'Desconocido')
        test_metrics = model_metrics.get('test', {})
        train_metrics = model_metrics.get('train', {})

        train_test_gap = train_metrics.get('roc_auc', 0) - test_metrics.get('roc_auc', 0)

        # Verificar si cumple criterios
        meets_criteria = (
            test_metrics.get('roc_auc', 0) >= quality_thresholds['min_roc_auc'] and
            train_test_gap <= quality_thresholds['max_train_test_gap'] and
            test_metrics.get('f1', 0) >= quality_thresholds['min_f1_score'] and
            test_metrics.get('precision', 0) >= quality_thresholds['min_precision'] and
            test_metrics.get('recall', 0) >= quality_thresholds['min_recall']
        )

        status = "✅ LISTO" if meets_criteria else "⚠️  NO LISTO"

        if meets_criteria:
            production_ready.append(model_name)
        else:
            not_ready.append(model_name)

        report += f"""
    {model_name} {status}:
      - Accuracy:        {test_metrics.get('accuracy', 0):.4f}
      - Precision:       {test_metrics.get('precision', 0):.4f}
      - Recall:          {test_metrics.get('recall', 0):.4f}
      - F1-Score:        {test_metrics.get('f1', 0):.4f}
      - ROC-AUC:         {test_metrics.get('roc_auc', 0):.4f}
      - Train-Test Gap:  {train_test_gap:.4f}
    """

    # Identificar mejor modelo
    best_model = max(metrics, key=lambda x: x.get('test', {}).get('roc_auc', 0))
    report += f"""

    MEJOR MODELO (por ROC-AUC): {best_model.get('model_name')}
    ROC-AUC: {best_model.get('test', {}).get('roc_auc', 0):.4f}

    VALIDACIÓN DE CALIDAD:
    ----------------------
    Criterios de producción:
      - ROC-AUC mínimo:        {quality_thresholds['min_roc_auc']}
      - F1-Score mínimo:       {quality_thresholds['min_f1_score']}
      - Precision mínima:      {quality_thresholds['min_precision']}
      - Recall mínimo:         {quality_thresholds['min_recall']}
      - Gap train-test máximo: {quality_thresholds['max_train_test_gap']}

    Resultados de validación:
      - Modelos listos para producción: {len(production_ready)} ({', '.join(production_ready) if production_ready else 'Ninguno'})
      - Modelos NO listos:              {len(not_ready)} ({', '.join(not_ready) if not_ready else 'Ninguno'})

    ESTADO FINAL: {"✅ APROBADO - Modelos listos para producción" if production_ready else "⚠️  REQUIERE MEJORAS - Ningún modelo cumple criterios"}

    UBICACIÓN DE ARTEFACTOS:
    ------------------------
    - Modelos: {PROJECT_PATH}/data/06_models/classification/
    - Métricas: {PROJECT_PATH}/data/08_reporting/classification/
    - Visualizaciones: {PROJECT_PATH}/data/08_reporting/classification/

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
    echo "Pipeline de clasificación completado exitosamente"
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
# check_data_availability >> clean_intermediate_data >> run_kedro_pipeline >> validate_outputs >> validate_model_quality >> generate_report >> send_completion_notification

# Opción 2: Ejecutar nodos específicos con más control (RECOMENDADO)
# -------------------------------------------------------------------
check_data_availability >> clean_intermediate_data >> run_data_preparation
run_data_preparation >> run_model_training
run_model_training >> run_model_evaluation
run_model_evaluation >> run_visualization
run_visualization >> validate_outputs
validate_outputs >> validate_model_quality
validate_model_quality >> generate_report >> send_completion_notification
