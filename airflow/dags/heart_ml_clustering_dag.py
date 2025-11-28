"""
DAG de Airflow para el Pipeline de Clustering de Pacientes.

Este DAG orquesta la ejecución del pipeline de clustering, desde la
ingesta y preparación de los datos hasta la evaluación final del modelo.
"""
from airflow import DAG
from airflow.operators.bash import BashOperator
from datetime import datetime, timedelta

# --- Constantes y Argumentos Default ---
# Usamos el python del entorno del contenedor de Airflow.
# El Dockerfile asegura que las dependencias están instaladas.
PYTHON_EXECUTABLE = "python3"
# Ruta al proyecto dentro del contenedor de Airflow
PROJECT_PATH = "/opt/airflow/kedro/heart-ml"
PIPELINE_SCRIPT_PATH = f"{PROJECT_PATH}/scripts/clustering_pipeline_logic.py"

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime(2025, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# --- Definición del DAG ---
with DAG(
    'heart_ml_clustering_pipeline',
    default_args=default_args,
    description='Pipeline completo para la segmentación de pacientes mediante clustering.',
    schedule_interval=timedelta(days=1),
    catchup=False,
    tags=['ml', 'clustering', 'heart-disease'],
) as dag:

    # Comando base para asegurar que se ejecuta en el directorio correcto
    base_cmd = f"cd {PROJECT_PATH} &&"

    # --- Definición de Tareas ---

    t1_load_prepare = BashOperator(
        task_id='load_and_prepare_data',
        bash_command=f"{base_cmd} {PYTHON_EXECUTABLE} {PIPELINE_SCRIPT_PATH} load_and_prepare",
        doc_md="""
        ### Tarea 1: Cargar y Preparar Datos
        - **Carga:** Ingesta el dataset raw `smoking_driking_dataset_Ver01.csv`.
        - **Limpia:** Elimina valores nulos.
        - **Transforma:** Aplica feature engineering (BMI, ratios, etc.) y codifica variables.
        - **Guarda:** Almacena los features y los datos limpios en formato Parquet para la siguiente tarea.
        """,
    )

    t2_scale = BashOperator(
        task_id='scale_features',
        bash_command=f"{base_cmd} {PYTHON_EXECUTABLE} {PIPELINE_SCRIPT_PATH} scale",
        doc_md="""
        ### Tarea 2: Escalar Features
        - **Carga:** Lee los features preprocesados.
        - **Escala:** Aplica `StandardScaler` para normalizar los datos.
        - **Guarda:** Almacena los datos escalados y el objeto `scaler` para uso futuro.
        """,
    )

    t3_reduce_dimensions = BashOperator(
        task_id='reduce_dimensions',
        bash_command=f"{base_cmd} {PYTHON_EXECUTABLE} {PIPELINE_SCRIPT_PATH} reduce",
        doc_md="""
        ### Tarea 3: Reducción de Dimensionalidad
        - **Carga:** Lee los features escalados.
        - **Reduce:** Aplica UMAP para reducir la dimensionalidad a un espacio más manejable.
        - **Guarda:** Almacena los datos en su nueva dimensión y el objeto `reducer` de UMAP.
        """,
    )

    t4_cluster = BashOperator(
        task_id='perform_clustering',
        bash_command=f"{base_cmd} {PYTHON_EXECUTABLE} {PIPELINE_SCRIPT_PATH} cluster",
        doc_md="""
        ### Tarea 4: Clustering con HDBSCAN
        - **Carga:** Lee los datos con dimensionalidad reducida.
        - **Clusteriza:** Aplica el algoritmo HDBSCAN con los parámetros optimizados.
        - **Guarda:** Almacena las etiquetas (labels) de los clusters y el objeto `clusterer`.
        """,
    )

    t5_evaluate = BashOperator(
        task_id='evaluate_and_save_results',
        bash_command=f"{base_cmd} {PYTHON_EXECUTABLE} {PIPELINE_SCRIPT_PATH} evaluate",
        doc_md="""
        ### Tarea 5: Evaluar y Guardar Resultados
        - **Carga:** Lee todos los artefactos necesarios (datos, labels, etc.).
        - **Evalúa:** Calcula métricas de calidad como Silhouette Score.
        - **Perfilamiento:** Genera un CSV con el perfil promedio de cada cluster.
        - **Visualiza:** Crea y guarda una imagen con la proyección 2D de los clusters.
        - **Guarda:** Almacena todos los reportes y métricas.
        """,
    )

    # --- Definición de Dependencias ---
    t1_load_prepare >> t2_scale >> t3_reduce_dimensions >> t4_cluster >> t5_evaluate