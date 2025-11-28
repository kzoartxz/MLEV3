"""
Script de clustering FINAL para smoking_drinking dataset.

OBJETIVO: Segmentar pacientes en grupos fenotípicos distintos basados en su
perfil de salud metabólica y cardiovascular, utilizando los parámetros
óptimos encontrados mediante optimización Bayesiana.

ENFOQUE:
1.  **Selección de Features Curada:** Foco en un conjunto reducido de variables
    de alto impacto clínico para minimizar el ruido y la redundancia.
2.  **Parámetros UMAP Optimizados:** Ajuste de `n_neighbors` y `min_dist` para
    balancear la estructura local y global, buscando una mejor separación
    de clusters.
3.  **Parámetros HDBSCAN Ajustados:** Modificación de `min_cluster_size` para
    capturar clusters de tamaño relevante y reducir la cantidad de ruido.
4.  **Análisis de Perfiles Enfocado:** Interpretación de los clusters resultantes
    en base a variables cardiovasculares y metabólicas clave.
5.  **Uso de Parámetros Pre-Optimizados:** Ejecuta el clustering directamente con
    los mejores hiperparámetros encontrados en la fase de optimización.
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Agregar el directorio src al path
sys.path.append(str(Path(__file__).parent.parent / "src"))

# Clustering
try:
    import hdbscan
    HDBSCAN_AVAILABLE = True
except ImportError:
    print("⚠️  HDBSCAN no disponible. Instalando...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "hdbscan"])
    import hdbscan
    HDBSCAN_AVAILABLE = True

try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    print("⚠️  UMAP no disponible. Instalando...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "umap-learn"])
    import umap
    UMAP_AVAILABLE = True



from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples
)
from sklearn.neighbors import KNeighborsClassifier

# ============================================================================
# CONFIGURACIÓN
# ============================================================================
SAMPLE_FRACTION = 0.3  # 30% del dataset para desarrollo rápido
USE_UMAP = True
USE_HDBSCAN = True
RANDOM_STATE = 42

# Mejores parámetros encontrados (después de optimización bayesiana en v3)
BEST_PARAMS = {
    'n_neighbors': 95,
    'min_dist': 0.0003893829205071643,
    'min_cluster_size': 3973,
    'min_samples': 64
}

print("="*80)
print("CLUSTERING FINAL - SMOKING & DRINKING DATASET")
print("="*80)
print(f"\nConfiguración:")
print(f"  - Dataset: smoking_driking_dataset_Ver01.csv")
print(f"  - Sample: {SAMPLE_FRACTION*100:.0f}%")
print(f"  - Reducción dimensional: UMAP")
print(f"  - Clustering: HDBSCAN")
print(f"\nUsando parámetros pre-optimizados:")
for k, v in BEST_PARAMS.items():
    print(f"  - {k}: {v}")
print("="*80)


def load_and_prepare_data(sample_fraction=0.3):
    """
    Carga y prepara el smoking_drinking dataset.
    """
    print("\n" + "="*80)
    print("ETAPA 1: CARGA Y PREPARACIÓN DE DATOS")
    print("="*80)

    # Cargar dataset
    print("\n[1/6] Cargando smoking_drinking dataset...")
    data_path = Path("data/01_raw/smoking_driking_dataset_Ver01.csv")
    df = pd.read_csv(data_path)
    print(f"  Dataset cargado: {df.shape}")

    # Muestreo
    print(f"\n[2/6] Tomando muestra del {sample_fraction*100:.0f}%...")
    df_sample = df.sample(frac=sample_fraction, random_state=RANDOM_STATE)
    print(f"  Muestra: {df_sample.shape}")

    # Análisis de valores faltantes
    print("\n[3/6] Analizando valores faltantes...")
    missing = df_sample.isnull().sum()
    missing_pct = (missing / len(df_sample)) * 100
    cols_with_missing = missing[missing > 0]

    if len(cols_with_missing) > 0:
        print(f"  Columnas con valores faltantes: {len(cols_with_missing)}")
        for col in cols_with_missing.index:
            print(f"    - {col}: {missing[col]} ({missing_pct[col]:.2f}%)")
    else:
        print("  ✓ No hay valores faltantes")

    # Eliminar filas con valores faltantes (este dataset es grande)
    print("\n[4/6] Eliminando filas con valores faltantes...")
    df_clean = df_sample.dropna()
    print(f"  Registros eliminados: {len(df_sample) - len(df_clean)}")
    print(f"  Registros finales: {len(df_clean)}")

    # Feature engineering
    print("\n[5/6] Creando features derivados clave...")

    # BMI es fundamental
    df_clean['bmi'] = df_clean['weight'] / ((df_clean['height'] / 100) ** 2)

    # Ratio cintura-altura (indicador de riesgo cardiovascular)
    df_clean['waist_height_ratio'] = df_clean['waistline'] / df_clean['height']

    # Ratio triglicéridos/HDL (indicador de resistencia a insulina)
    df_clean['tg_hdl_ratio'] = df_clean['triglyceride'] / df_clean['HDL_chole']

    # Ratio AST/ALT (indicador de función hepática)
    df_clean['ast_alt_ratio'] = df_clean['SGOT_AST'] / df_clean['SGOT_ALT']

    # Codificar variables categóricas
    print("\n[6/6] Codificando y seleccionando features finales...")
    df_clean['sex_encoded'] = df_clean['sex'].map({'Male': 1, 'Female': 0})
    df_clean['is_smoker'] = df_clean['SMK_stat_type_cd'].notna().astype(int)
    df_clean['is_drinker'] = df_clean['DRK_YN'].map({'Y': 1, 'N': 0})

    # ========================================================================
    # SELECCIÓN DE FEATURES CURADA (v2)
    # ------------------------------------------------------------------------
    # Se reduce la cantidad de features para enfocarse en los más relevantes
    # y evitar redundancia y ruido.
    # ========================================================================
    feature_cols = [
        # Demográficos y Antropométricos
        'age',
        'sex_encoded',
        'bmi',
        'waist_height_ratio',

        # Presión Arterial
        'SBP', # Sistólica
        'DBP', # Diastólica

        # Perfil Lipídico
        'tot_chole',
        'HDL_chole',
        'LDL_chole',
        'triglyceride',
        'tg_hdl_ratio', # Feature derivado importante

        # Glucosa / Metabólico
        'BLDS', # Glucosa en ayunas

        # Función Hepática
        'SGOT_AST',
        'SGOT_ALT',
        'gamma_GTP',
        'ast_alt_ratio', # Feature derivado

        # Biomarcadores Adicionales
        'hemoglobin',
        'serum_creatinine', # Función renal
        'urine_protein',

        # Hábitos
        'is_smoker',
        'is_drinker'
    ]

    X = df_clean[feature_cols].copy()

    # Manejar infinitos (de divisiones)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())

    print(f"\n✓ Preparación completada")
    print(f"  Features finales: {X.shape[1]}")
    print(f"  Registros finales: {X.shape[0]}")

    return X, df_clean, feature_cols


def scale_features(X):
    """
    Escala features usando StandardScaler.
    """
    print("\n" + "="*80)
    print("ETAPA 2: ESCALADO DE FEATURES")
    print("="*80)

    print("\nUsando StandardScaler...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"✓ Features escalados: {X_scaled.shape}")

    return X_scaled, scaler








def analyze_cluster_profiles(X, labels, feature_cols, df_original):
    """
    Analiza perfiles de cada cluster.
    """
    print("\n" + "="*80)
    print("ETAPA 5: ANÁLISIS DE PERFILES DE CLUSTERS")
    print("="*80)

    X_df = pd.DataFrame(X, columns=feature_cols)
    X_df['cluster'] = labels

    # Agregar variables originales
    X_df['sex'] = df_original['sex'].values

    # Variables clave para análisis
    key_vars = [
        'age', 'bmi', 'SBP', 'DBP', 'tot_chole', 'HDL_chole',
        'LDL_chole', 'triglyceride', 'BLDS'
    ]

    profiles = []

    # Analizar cada cluster (excluyendo noise)
    valid_clusters = sorted([c for c in X_df['cluster'].unique() if c != -1])

    for cluster in valid_clusters:
        cluster_data = X_df[X_df['cluster'] == cluster]

        profile = {
            'cluster': cluster,
            'size': len(cluster_data),
            'pct': len(cluster_data) / len(X_df) * 100
        }

        for var in key_vars:
            if var in cluster_data.columns:
                profile[f'{var}_mean'] = cluster_data[var].mean()
                profile[f'{var}_median'] = cluster_data[var].median()
                profile[f'{var}_std'] = cluster_data[var].std()

        # Sexo predominante
        sex_counts = cluster_data['sex'].value_counts()
        if len(sex_counts) > 0:
            profile['sex_predominant'] = sex_counts.index[0]
            profile['sex_predominant_pct'] = (sex_counts.iloc[0] / len(cluster_data)) * 100

        profiles.append(profile)

    profiles_df = pd.DataFrame(profiles)

    # Imprimir perfiles
    print("\nPERFILES DE CLUSTERS:")
    print("="*80)

    for idx, row in profiles_df.iterrows():
        cluster = int(row['cluster'])
        size = int(row['size'])
        pct = row['pct']

        print(f"\n{'='*80}")
        print(f"CLUSTER {cluster} (n={size:,}, {pct:.1f}%)")
        print(f"{'='*80}")

        print(f"  Edad: {row.get('age_mean', 0):.1f} ± {row.get('age_std', 0):.1f} años")
        print(f"  Sexo predominante: {row.get('sex_predominant', 'N/A')} ({row.get('sex_predominant_pct', 0):.1f}%)")
        print(f"  BMI: {row.get('bmi_mean', 0):.1f} ± {row.get('bmi_std', 0):.1f}")
        print(f"  Presión sistólica: {row.get('SBP_mean', 0):.1f} ± {row.get('SBP_std', 0):.1f} mmHg")
        print(f"  Presión diastólica: {row.get('DBP_mean', 0):.1f} ± {row.get('DBP_std', 0):.1f} mmHg")
        print(f"  Colesterol total: {row.get('tot_chole_mean', 0):.1f} ± {row.get('tot_chole_std', 0):.1f} mg/dL")
        print(f"  HDL: {row.get('HDL_chole_mean', 0):.1f} ± {row.get('HDL_chole_std', 0):.1f} mg/dL")
        print(f"  LDL: {row.get('LDL_chole_mean', 0):.1f} ± {row.get('LDL_chole_std', 0):.1f} mg/dL")
        print(f"  Triglicéridos: {row.get('triglyceride_mean', 0):.1f} ± {row.get('triglyceride_std', 0):.1f} mg/dL")
        print(f"  Glucosa: {row.get('BLDS_mean', 0):.1f} ± {row.get('BLDS_std', 0):.1f} mg/dL")


    # Análisis de noise si existe
    noise_data = X_df[X_df['cluster'] == -1]
    if len(noise_data) > 0:
        print(f"\n{'='*80}")
        print(f"PUNTOS DE RUIDO (n={len(noise_data):,}, {len(noise_data)/len(X_df)*100:.1f}%)")
        print(f"{'='*80}")
        print("  Estos son pacientes con perfiles atípicos que no encajan en ningún cluster")

    return profiles_df


def create_visualizations(X_reduced, labels, metrics, output_dir):
    """
    Crea visualizaciones de los clusters.
    """
    print("\n" + "="*80)
    print("ETAPA 6: GENERACIÓN DE VISUALIZACIONES")
    print("="*80)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Proyección 2D de clusters
    print("\n[1/3] Proyección 2D de clusters...")

    if X_reduced.shape[1] > 2:
        # Reducir a 2D para visualización
        pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
        X_2d = pca_2d.fit_transform(X_reduced)
    else:
        X_2d = X_reduced

    fig, ax = plt.subplots(figsize=(12, 8))

    # Plotear cada cluster
    unique_labels = set(labels)
    colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_labels)))

    for k, col in zip(unique_labels, colors):
        if k == -1:
            col = [0, 0, 0, 1]  # Negro para ruido
            label = 'Ruido'
        else:
            label = f'Cluster {k}'

        class_mask = (labels == k)
        xy = X_2d[class_mask]

        ax.scatter(xy[:, 0], xy[:, 1],
                  c=[col],
                  label=label,
                  alpha=0.6 if k == -1 else 0.7,
                  s=20 if k == -1 else 30,
                  edgecolors='k' if k != -1 else 'none',
                  linewidths=0.5)

    ax.set_xlabel('Componente 1', fontsize=12)
    ax.set_ylabel('Componente 2', fontsize=12)
    ax.set_title('Clustering - Smoking & Drinking Dataset\n(Proyección 2D)',
                fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'clusters_2d.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Guardado: clusters_2d.png")
    plt.close()

    # 2. Distribución de tamaños de clusters
    print("\n[2/3] Distribución de clusters...")

    unique, counts = np.unique(labels, return_counts=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    colors_bar = ['black' if l == -1 else f'C{i}' for i, l in enumerate(unique)]
    labels_bar = ['Ruido' if l == -1 else f'Cluster {l}' for l in unique]

    bars = ax.bar(range(len(unique)), counts, color=colors_bar, alpha=0.7, edgecolor='k')
    ax.set_xticks(range(len(unique)))
    ax.set_xticklabels(labels_bar)
    ax.set_ylabel('Número de pacientes', fontsize=12)
    ax.set_title('Distribución de Tamaños de Clusters', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    # Agregar porcentajes
    for i, (bar, count) in enumerate(zip(bars, counts)):
        pct = (count / len(labels)) * 100
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
               f'{count:,}\n({pct:.1f}%)',
               ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_dir / 'cluster_distribution.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Guardado: cluster_distribution.png")
    plt.close()

    # 3. Métricas de calidad
    print("\n[3/3] Métricas de calidad...")

    fig, ax = plt.subplots(figsize=(10, 6))

    metric_names = []
    metric_values = []

    if metrics['silhouette'] is not None:
        metric_names.append('Silhouette\nScore')
        metric_values.append(metrics['silhouette'])

    if metrics.get('davies') is not None:
        metric_names.append('Davies-Bouldin\n(invertido)')
        metric_values.append(1 / (1 + metrics['davies']))  # Invertir para que mayor sea mejor

    if metrics.get('validity') is not None:
        metric_names.append('DBCV\nScore')
        metric_values.append(metrics['validity'])

    if metric_values:
        bars = ax.bar(range(len(metric_names)), metric_values,
                     color=['steelblue', 'coral', 'mediumseagreen'][:len(metric_names)],
                     alpha=0.7, edgecolor='k')
        ax.set_xticks(range(len(metric_names)))
        ax.set_xticklabels(metric_names)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Métricas de Calidad del Clustering', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 1)
        ax.grid(axis='y', alpha=0.3)
        ax.axhline(y=0.5, color='green', linestyle='--', alpha=0.5, label='Threshold 0.5')
        ax.legend()

        # Agregar valores
        for bar, val in zip(bars, metric_values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                   f'{val:.3f}',
                   ha='center', va='bottom', fontsize=11, fontweight='bold')

        plt.tight_layout()
        plt.savefig(output_dir / 'clustering_metrics.png', dpi=300, bbox_inches='tight')
        print(f"  ✓ Guardado: clustering_metrics.png")
        plt.close()

    print(f"\n✓ Visualizaciones guardadas en: {output_dir}")


def save_results(labels, metrics, profiles_df, scaler, reducer, output_dir):
    """
    Guarda resultados y modelos.
    """
    print("\n" + "="*80)
    print("ETAPA 7: GUARDADO DE RESULTADOS")
    print("="*80)

    models_dir = Path("data/06_models/clustering_smoking_drinking")
    reporting_dir = Path(output_dir)

    models_dir.mkdir(parents=True, exist_ok=True)
    reporting_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Guardar labels
    import pickle
    with open(models_dir / "cluster_labels.pkl", 'wb') as f:
        pickle.dump(labels, f)
    print(f"  ✓ Labels guardados")

    # Guardar scaler y reducer
    with open(models_dir / "scaler.pkl", 'wb') as f:
        pickle.dump(scaler, f)
    if reducer:
        with open(models_dir / "reducer.pkl", 'wb') as f:
            pickle.dump(reducer, f)
    print(f"  ✓ Modelos guardados")

    # Guardar perfiles
    profiles_df.to_csv(reporting_dir / f"cluster_profiles_{timestamp}.csv", index=False)
    print(f"  ✓ Perfiles guardados")

    # Guardar métricas
    import json
    metrics_clean = {k: float(v) if v is not None and not isinstance(v, np.ndarray) else str(v)
                    for k, v in metrics.items() if k != 'probabilities' and k != 'best_params'}

    if 'best_params' in metrics:
        # Ensure values in best_params are serializable
        metrics_clean['best_params'] = {k: (int(v) if isinstance(v, (np.int64, np.int32)) else float(v)) for k, v in metrics['best_params'].items()}

    with open(reporting_dir / f"clustering_metrics_{timestamp}.json", 'w') as f:
        json.dump(metrics_clean, f, indent=2)
    print(f"  ✓ Métricas guardadas")

    print(f"\n✓ Resultados guardados en:")
    print(f"    - Modelos: {models_dir}")
    print(f"    - Reportes: {reporting_dir}")





def run():
    """
    Función principal.
    """
    print("\n" + "="*80)
    print("INICIO DEL PIPELINE DE CLUSTERING")
    print("="*80)
    print(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # 1. Cargar y preparar datos
    X, df_original, feature_cols = load_and_prepare_data(sample_fraction=SAMPLE_FRACTION)

    # 2. Escalar
    X_scaled, scaler = scale_features(X)

    # Usar los parámetros óptimos
    best_params = BEST_PARAMS
    
    # ============================================================================
    # ETAPA 3: APLICACIÓN DE CLUSTERING CON PARÁMETROS ÓPTIMOS
    # ============================================================================
    print("\n" + "="*80)
    print("ETAPA 3: APLICACIÓN DE CLUSTERING CON PARÁMETROS ÓPTIMOS")
    print("="*80)

    # 3a. Reducción dimensional con UMAP
    print("\nAplicando UMAP con parámetros óptimos...")
    reducer = umap.UMAP(
        n_components=10,
        n_neighbors=best_params['n_neighbors'],
        min_dist=best_params['min_dist'],
        metric='euclidean',
        random_state=RANDOM_STATE
    )
    X_reduced = reducer.fit_transform(X_scaled)
    print(f"✓ Reducción completada: {X_scaled.shape[1]} → {X_reduced.shape[1]} dimensiones")

    # 3b. Clustering con HDBSCAN
    print("\nAplicando HDBSCAN con parámetros óptimos...")
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=best_params['min_cluster_size'],
        min_samples=best_params['min_samples'],
        metric='euclidean',
        cluster_selection_method='eom'
    )
    labels = clusterer.fit_predict(X_reduced)
    
    # 4. Evaluación final
    print("\n" + "="*80)
    print("ETAPA 4: EVALUACIÓN FINAL DEL CLUSTERING")
    print("="*80)
    
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    
    print(f"\n✓ Clustering completado:")
    print(f"    - Clusters encontrados: {n_clusters}")
    print(f"    - Puntos de ruido: {n_noise} ({n_noise/len(labels)*100:.2f}%)")

    metrics = {'best_params': best_params}
    valid_mask = labels != -1
    X_reduced_valid = X_reduced[valid_mask]
    labels_valid = labels[valid_mask]

    if len(set(labels_valid)) > 1:
        sample_size = min(50000, len(X_reduced_valid))
        indices = np.random.choice(len(X_reduced_valid), sample_size, replace=False)
        
        metrics['silhouette'] = silhouette_score(X_reduced_valid[indices], labels_valid[indices])
        metrics['calinski'] = calinski_harabasz_score(X_reduced_valid, labels_valid)
        metrics['davies'] = davies_bouldin_score(X_reduced_valid, labels_valid)

        print(f"    - Silhouette: {metrics['silhouette']:.4f}")
        print(f"    - Calinski-Harabasz: {metrics['calinski']:.2f}")
        print(f"    - Davies-Bouldin: {metrics['davies']:.4f}")
    else:
        metrics['silhouette'] = metrics['calinski'] = metrics['davies'] = None

    # 5. Análisis de perfiles
    profiles_df = analyze_cluster_profiles(X, labels, feature_cols, df_original)

    # 6. Visualizaciones
    output_dir = Path("data/08_reporting/clustering_smoking_drinking")
    create_visualizations(X_reduced, labels, metrics, output_dir)

    # 7. Guardar resultados
    save_results(labels, metrics, profiles_df, scaler, reducer, output_dir)

    # Resumen final
    print("\n" + "="*80)
    print("RESUMEN FINAL")
    print("="*80)

    print(f"\n✓ Clustering completado exitosamente")
    print(f"\n📊 Resultados:")
    print(f"    - Clusters encontrados: {n_clusters}")
    print(f"    - Pacientes totales: {len(labels):,}")
    print(f"    - Puntos de ruido: {n_noise:,} ({n_noise/len(labels)*100:.1f}%)")

    if metrics['silhouette'] is not None:
        print(f"\n📈 Métricas de calidad:")
        print(f"    - Silhouette Score: {metrics['silhouette']:.4f}")
        if metrics['silhouette'] > 0.5:
            print(f"      ✓ EXCELENTE - Clusters bien separados")
        elif metrics['silhouette'] > 0.3:
            print(f"      ✓ BUENO - Clusters razonablemente separados")
        elif metrics['silhouette'] > 0.2:
            print(f"      ⚠ MODERADO - Clusters con cierto solapamiento")
        else:
            print(f"      ⚠ BAJO - Clusters poco definidos")

        if metrics['davies'] is not None:
            print(f"    - Davies-Bouldin: {metrics['davies']:.4f} (menor es mejor)")

    print(f"\n📁 Resultados guardados en:")
    print(f"    - data/06_models/clustering_smoking_drinking/")
    print(f"    - data/08_reporting/clustering_smoking_drinking/")

    print("\n" + "="*80)
    print("✓ PIPELINE COMPLETADO")
    print("="*80)
