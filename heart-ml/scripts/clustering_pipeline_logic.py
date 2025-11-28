"""
Módulo de Lógica para el Pipeline de Clustering.

Este script contiene las funciones modulares que definen cada paso del
pipeline de clustering, desde la carga de datos hasta la evaluación.
Está diseñado para ser orquestado por un DAG de Airflow.
"""
import os
print(f"DEBUG: Executing file @ {os.path.abspath(__file__)}")
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import pickle
import json

# --- Dependencias de ML ---
import umap
import hdbscan
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score
)

# --- Constantes ---
RANDOM_STATE = 42
SAMPLE_FRACTION = 0.1 # 10% para agilidad en la ejecución
BASE_DATA_DIR = Path("data")
RAW_DATA_PATH = BASE_DATA_DIR / "01_raw/smoking_driking_dataset_Ver01.csv"
INTERMEDIATE_DIR = BASE_DATA_DIR / "02_intermediate/clustering"
MODELS_DIR = BASE_DATA_DIR / "06_models/clustering_pipeline"
REPORTING_DIR = BASE_DATA_DIR / "08_reporting/clustering_pipeline"

# Crear directorios si no existen
INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTING_DIR.mkdir(parents=True, exist_ok=True)


def load_and_prepare_data():
    """
    Carga, limpia, transforma y guarda los datos preparados.
    """
    print("--- 1. Cargando y Preparando Datos ---")
    df = pd.read_csv(RAW_DATA_PATH)
    print(f"Cargados {len(df)} registros del archivo raw.")

    df_sample = df.sample(frac=SAMPLE_FRACTION, random_state=RANDOM_STATE)
    print(f"Muestreados {len(df_sample)} registros (fracción: {SAMPLE_FRACTION}).")

    df_clean = df_sample.dropna().copy()
    print(f"Datos limpios después de eliminar nulos. Shape: {df_clean.shape}.")

    # Feature Engineering
    df_clean.loc[:, 'bmi'] = df_clean['weight'] / ((df_clean['height'] / 100) ** 2)
    df_clean.loc[:, 'waist_height_ratio'] = df_clean['waistline'] / df_clean['height']
    df_clean.loc[:, 'tg_hdl_ratio'] = df_clean['triglyceride'] / df_clean['HDL_chole']
    df_clean.loc[:, 'ast_alt_ratio'] = df_clean['SGOT_AST'] / df_clean['SGOT_ALT']
    print("Feature engineering completado. Nuevas columnas: 'bmi', 'waist_height_ratio', etc.")

    # Codificación
    df_clean.loc[:, 'sex_encoded'] = df_clean['sex'].map({'Male': 1, 'Female': 0})
    df_clean.loc[:, 'is_smoker'] = df_clean['SMK_stat_type_cd'].notna().astype(int)
    df_clean.loc[:, 'is_drinker'] = df_clean['DRK_YN'].map({'Y': 1, 'N': 0})

    feature_cols = [
        'age', 'sex_encoded', 'bmi', 'waist_height_ratio', 'SBP', 'DBP', 
        'tot_chole', 'HDL_chole', 'LDL_chole', 'triglyceride', 'tg_hdl_ratio', 
        'BLDS', 'SGOT_AST', 'SGOT_ALT', 'gamma_GTP', 'ast_alt_ratio', 
        'hemoglobin', 'serum_creatinine', 'urine_protein', 'is_smoker', 'is_drinker'
    ]
    print(f"Columnas de features seleccionadas: {feature_cols}")

    X = df_clean[feature_cols].copy().replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())
    
    # Guardar resultados para la siguiente tarea
    X.to_parquet(INTERMEDIATE_DIR / "features.parquet")
    df_clean.to_parquet(INTERMEDIATE_DIR / "original_data_clean.parquet")

    print(f"Datos preparados y guardados. Shape de features: {X.shape}")
    print("Datos de features y datos originales limpios guardados en formato Parquet.")


def scale_features():
    """
    Carga los features, los escala y guarda el resultado.
    """
    print("--- 2. Escalando Features ---")
    X = pd.read_parquet(INTERMEDIATE_DIR / "features.parquet")
    print(f"Cargados features para escalar. Shape: {X.shape}.")
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("Features escalados con StandardScaler.")
    
    # Guardar scaler y datos escalados
    pd.DataFrame(X_scaled, columns=X.columns).to_parquet(INTERMEDIATE_DIR / "features_scaled.parquet")
    with open(MODELS_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
        
    print("Scaler y features escalados guardados.")


def reduce_dimensions():
    """
    Reduce la dimensionalidad de los datos usando UMAP.
    """
    print("--- 3. Reduciendo Dimensionalidad con UMAP ---")
    X_scaled = pd.read_parquet(INTERMEDIATE_DIR / "features_scaled.parquet")
    print(f"Cargados features escalados. Shape: {X_scaled.shape}.")

    print("Iniciando reducción de dimensionalidad con UMAP...")
    reducer = umap.UMAP(
        n_components=10,
        n_neighbors=95,
        min_dist=0.0003,
        metric='euclidean',
        random_state=RANDOM_STATE
    )
    X_reduced = reducer.fit_transform(X_scaled)
    print(f"Reducción de dimensionalidad completada. Nuevo shape: {X_reduced.shape}.")

    # Guardar reducer y datos reducidos
    pd.DataFrame(X_reduced).to_parquet(INTERMEDIATE_DIR / "features_reduced.parquet")
    with open(MODELS_DIR / "reducer_umap.pkl", "wb") as f:
        pickle.dump(reducer, f)
        
    print("Reducer UMAP y datos reducidos guardados.")


def perform_clustering():
    """
    Realiza el clustering con HDBSCAN.
    """
    print("--- 4. Realizando Clustering con HDBSCAN ---")
    X_reduced = pd.read_parquet(INTERMEDIATE_DIR / "features_reduced.parquet")
    print(f"Cargados datos con dimensionalidad reducida. Shape: {X_reduced.shape}.")

    print("Iniciando clustering con HDBSCAN...")
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=3973,
        min_samples=64,
        metric='euclidean',
        cluster_selection_method='eom'
    )
    labels = clusterer.fit_predict(X_reduced.values)
    num_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    print(f"Clustering completado. Se encontraron {num_clusters} clusters (y ruido).")

    # Guardar clusterer y labels
    np.save(INTERMEDIATE_DIR / "labels.npy", labels)
    with open(MODELS_DIR / "clusterer_hdbscan.pkl", "wb") as f:
        pickle.dump(clusterer, f)
        
    print("Clusterer HDBSCAN y etiquetas guardadas.")


def evaluate_and_save_results():
    """
    Evalúa los clusters, genera perfiles, visualizaciones y guarda todo.
    """
    print("--- 5. Evaluando y Guardando Resultados ---")
    X = pd.read_parquet(INTERMEDIATE_DIR / "features.parquet")
    X_reduced = pd.read_parquet(INTERMEDIATE_DIR / "features_reduced.parquet").values
    labels = np.load(INTERMEDIATE_DIR / "labels.npy")
    df_original = pd.read_parquet(INTERMEDIATE_DIR / "original_data_clean.parquet")
    print("Cargados todos los artefactos para evaluación.")

    # --- Evaluación ---
    metrics = {}
    valid_mask = labels != -1
    if np.sum(valid_mask) > 0 and len(set(labels[valid_mask])) > 1:
        sample_size = min(50000, np.sum(valid_mask))
        indices = np.random.choice(np.where(valid_mask)[0], sample_size, replace=False)
        metrics['silhouette'] = silhouette_score(X_reduced[indices], labels[indices])
        metrics['davies_bouldin'] = davies_bouldin_score(X_reduced[valid_mask], labels[valid_mask])
    
    # Convertir todos los valores float de numpy a float nativo de Python para serialización JSON
    metrics_serializable = {k: float(v) for k, v in metrics.items()}
    
    print("Métricas de Calidad:")
    print(metrics_serializable)
    with open(REPORTING_DIR / "clustering_metrics.json", "w") as f:
        json.dump(metrics_serializable, f, indent=4)
    print("Métricas de evaluación guardadas en JSON.")

    # --- Análisis de Perfiles ---
    print("Generando perfiles de clusters...")
    X_df = X.copy()
    X_df['cluster'] = labels
    X_df['sex'] = df_original['sex'].values
    key_vars = ['age', 'bmi', 'SBP', 'DBP', 'tot_chole', 'HDL_chole', 'triglyceride', 'BLDS']
    profile = X_df.groupby('cluster')[key_vars].mean()
    profile['size'] = X_df['cluster'].value_counts()
    print("Head del perfil de clusters:")
    print(profile.head())
    profile.to_csv(REPORTING_DIR / "cluster_profiles.csv")
    print("Perfiles de Clusters guardados en 'cluster_profiles.csv'")

    # --- Visualización ---
    print("Generando visualización 2D de los clusters...")
    X_2d = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X_reduced)
    plt.figure(figsize=(12, 8))
    unique_labels = sorted(list(set(labels)))
    for k in unique_labels:
        mask = (labels == k)
        if k == -1:
            plt.scatter(X_2d[mask, 0], X_2d[mask, 1], s=10, c='gray', alpha=0.3, label='Ruido')
        else:
            plt.scatter(X_2d[mask, 0], X_2d[mask, 1], s=30, alpha=0.7, label=f'Cluster {k}')
    plt.title('Proyección 2D de Clusters', fontsize=16)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig(REPORTING_DIR / "clusters_2d_projection.png")
    print("Visualización de clusters guardada en archivo PNG.")
    

def main(task):
    """Función principal para ejecutar una tarea específica."""
    if task == "load_and_prepare":
        load_and_prepare_data()
    elif task == "scale":
        scale_features()
    elif task == "reduce":
        reduce_dimensions()
    elif task == "cluster":
        perform_clustering()
    elif task == "evaluate":
        evaluate_and_save_results()
    else:
        print(f"Tarea desconocida: {task}")
        sys.exit(1)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Uso: python clustering_pipeline_logic.py <tarea>")
        print("Tareas: load_and_prepare, scale, reduce, cluster, evaluate")
        sys.exit(1)
    main(sys.argv[1])
