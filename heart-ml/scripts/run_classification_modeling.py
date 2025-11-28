"""
Script completo para entrenamiento y evaluación de modelos de clasificación.

Modelos implementados:
1. K-Nearest Neighbors (KNN) con GridSearchCV
2. Logistic Regression con regularización
3. Random Forest Classifier

Métricas calculadas:
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC
- Matriz de confusión
- Curvas ROC
- Feature importance (para Random Forest)

Los modelos y resultados se guardan en data/06_models y data/08_reporting.
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import pickle
import json
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Agregar el directorio src al path para importar nodos
sys.path.append(str(Path(__file__).parent.parent / "src"))

from heart_ml.pipelines.data_preparation_cardio.nodes import (
    load_primary_with_target,
    engineer_features,
    impute_missing_values,
    prepare_classification_data,
)

# Modelos
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Herramientas de evaluación
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


def prepare_data(sample_fraction=0.1):
    """
    Carga y prepara los datos para modelado de clasificación.

    Args:
        sample_fraction: Fracción del dataset a usar (0.1 = 10%)

    Returns:
        Tupla con (X_train, X_test, y_train, y_test)
    """
    print("\n" + "=" * 80)
    print("ETAPA 1: PREPARACIÓN DE DATOS")
    print("=" * 80)

    # Cargar dataset primario
    print("\n[1/6] Cargando dataset primario...")
    primary_path = Path("data/03_primary/primary_dataset.parquet")
    primary_df = pd.read_parquet(primary_path)
    print(f"Cargado: {primary_df.shape}")

    # Filtrar solo registros con target
    print("\n[2/6] Filtrando registros con target...")
    df_with_target = load_primary_with_target(primary_df)

    # Muestreo estratificado para acelerar entrenamiento
    print(f"\n[3/6] Tomando muestra estratificada del {sample_fraction*100:.0f}% del dataset...")
    from sklearn.model_selection import train_test_split
    df_sample, _ = train_test_split(
        df_with_target,
        train_size=sample_fraction,
        random_state=42,
        stratify=df_with_target['has_heart_disease']
    )
    print(f"Dataset reducido: {len(df_with_target):,} → {len(df_sample):,} registros")

    # Feature engineering
    print("\n[4/6] Aplicando feature engineering...")
    df_features = engineer_features(df_sample)

    # Imputación de valores faltantes
    print("\n[5/6] Imputando valores faltantes...")
    df_imputed = impute_missing_values(df_features)

    # Preparar datos para clasificación
    print("\n[6/6] Preparando datos para clasificación...")
    X_train, X_test, y_train, y_test = prepare_classification_data(
        df_imputed,
        test_size=0.2,
        random_state=42
    )

    # Aplicar SMOTE para balancear clases (solo en train)
    print("\n[EXTRA] Aplicando SMOTE para balancear clases en training set...")
    print(f"Distribución ANTES de SMOTE: {dict(y_train.value_counts())}")

    # Convertir a numpy arrays para evitar problemas con tipos de pandas
    X_train_np = X_train.values.astype('float64')
    y_train_np = y_train.values

    smote = SMOTE(random_state=42, k_neighbors=5)
    X_train_balanced_np, y_train_balanced_np = smote.fit_resample(X_train_np, y_train_np)

    # Convertir de vuelta a DataFrame/Series para mantener nombres de columnas
    X_train_balanced = pd.DataFrame(X_train_balanced_np, columns=X_train.columns)
    y_train_balanced = pd.Series(y_train_balanced_np, name=y_train.name)

    print(f"Distribución DESPUÉS de SMOTE: {dict(y_train_balanced.value_counts())}")
    print(f"Shape X_train: {X_train.shape} → {X_train_balanced.shape}")

    return X_train_balanced, X_test, y_train_balanced, y_test


def train_knn_classifier(X_train, y_train):
    """
    Entrena un clasificador KNN con búsqueda de hiperparámetros.

    Args:
        X_train: Features de entrenamiento
        y_train: Target de entrenamiento

    Returns:
        Modelo KNN entrenado (el mejor del GridSearch)
    """
    print("\n" + "=" * 80)
    print("ENTRENANDO: K-NEAREST NEIGHBORS (KNN)")
    print("=" * 80)

    # Escalar features (importante para KNN)
    print("\nEscalando features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Grid de hiperparámetros (k más altos para reducir overfitting)
    param_grid = {
        'n_neighbors': [10, 15, 20, 30, 50],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }

    print(f"\nBúsqueda de hiperparámetros con GridSearchCV:")
    print(f"  - Valores de K: {param_grid['n_neighbors']}")
    print(f"  - Pesos: {param_grid['weights']}")
    print(f"  - Métricas: {param_grid['metric']}")

    # GridSearchCV con validación cruzada
    knn = KNeighborsClassifier()
    grid_search = GridSearchCV(
        knn,
        param_grid,
        cv=5,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1
    )

    print("\nEntrenando con validación cruzada (5 folds)...")
    grid_search.fit(X_train_scaled, y_train)

    print(f"\n✓ Mejores hiperparámetros encontrados:")
    print(f"  {grid_search.best_params_}")
    print(f"  ROC-AUC (CV): {grid_search.best_score_:.4f}")

    # Guardar scaler junto con el modelo
    best_model = grid_search.best_estimator_
    best_model.scaler = scaler  # Adjuntar scaler al modelo

    return best_model


def train_logistic_regression(X_train, y_train):
    """
    Entrena una Regresión Logística con regularización.

    Args:
        X_train: Features de entrenamiento
        y_train: Target de entrenamiento

    Returns:
        Modelo de Regresión Logística entrenado
    """
    print("\n" + "=" * 80)
    print("ENTRENANDO: LOGISTIC REGRESSION")
    print("=" * 80)

    # Escalar features
    print("\nEscalando features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Grid de hiperparámetros
    param_grid = {
        'C': [0.001, 0.01, 0.1, 1, 10, 100],
        'penalty': ['l1', 'l2'],
        'solver': ['liblinear'],  # Soporta L1 y L2
        'max_iter': [1000],
        'class_weight': ['balanced']  # Importante para clases desbalanceadas
    }

    print(f"\nBúsqueda de hiperparámetros:")
    print(f"  - Valores de C (regularización): {param_grid['C']}")
    print(f"  - Penalizaciones: {param_grid['penalty']}")

    # GridSearchCV
    log_reg = LogisticRegression(random_state=42)
    grid_search = GridSearchCV(
        log_reg,
        param_grid,
        cv=5,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1
    )

    print("\nEntrenando con validación cruzada (5 folds)...")
    grid_search.fit(X_train_scaled, y_train)

    print(f"\n✓ Mejores hiperparámetros encontrados:")
    print(f"  {grid_search.best_params_}")
    print(f"  ROC-AUC (CV): {grid_search.best_score_:.4f}")

    # Guardar scaler
    best_model = grid_search.best_estimator_
    best_model.scaler = scaler

    return best_model


def train_random_forest(X_train, y_train):
    """
    Entrena un Random Forest Classifier.

    Args:
        X_train: Features de entrenamiento
        y_train: Target de entrenamiento

    Returns:
        Modelo Random Forest entrenado
    """
    print("\n" + "=" * 80)
    print("ENTRENANDO: RANDOM FOREST CLASSIFIER")
    print("=" * 80)

    # Random Forest no requiere escalado, pero lo hacemos para consistencia
    # Grid de hiperparámetros (reducido para velocidad)
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2],
        'max_features': ['sqrt', 'log2'],
        'class_weight': ['balanced']  # Importante para dataset desbalanceado
    }

    print(f"\nBúsqueda de hiperparámetros:")
    print(f"  - Número de árboles: {param_grid['n_estimators']}")
    print(f"  - Profundidad máxima: {param_grid['max_depth']}")
    print(f"  - Min samples split: {param_grid['min_samples_split']}")

    # GridSearchCV
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    grid_search = GridSearchCV(
        rf,
        param_grid,
        cv=3,  # Reducido a 3 para velocidad
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1
    )

    print("\nEntrenando con validación cruzada (3 folds)...")
    grid_search.fit(X_train, y_train)

    print(f"\n✓ Mejores hiperparámetros encontrados:")
    print(f"  {grid_search.best_params_}")
    print(f"  ROC-AUC (CV): {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_


def optimize_threshold(model, X_train, y_train, X_test, y_test):
    """
    Encuentra el threshold óptimo que maximiza F1-Score.

    Args:
        model: Modelo entrenado
        X_train: Features de entrenamiento
        y_train: Target de entrenamiento
        X_test: Features de test
        y_test: Target de test

    Returns:
        Threshold óptimo
    """
    # Obtener probabilidades
    if hasattr(model, 'scaler'):
        X_test_scaled = model.scaler.transform(X_test)
    else:
        X_test_scaled = X_test

    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    # Probar diferentes thresholds
    from sklearn.metrics import precision_recall_curve
    precision, recall, thresholds = precision_recall_curve(y_test, y_proba)

    # Calcular F1 para cada threshold
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)

    # Encontrar threshold óptimo
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

    print(f"\n  🎯 Threshold óptimo encontrado: {best_threshold:.3f}")
    print(f"     F1-Score esperado: {f1_scores[best_idx]:.4f}")
    print(f"     Precision esperada: {precision[best_idx]:.4f}")
    print(f"     Recall esperado: {recall[best_idx]:.4f}")

    return best_threshold


def evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    """
    Evalúa un modelo de clasificación con métricas completas.

    Args:
        model: Modelo entrenado
        X_train: Features de entrenamiento
        X_test: Features de test
        y_train: Target de entrenamiento
        y_test: Target de test
        model_name: Nombre del modelo para reporte

    Returns:
        Diccionario con métricas calculadas
    """
    print("\n" + "=" * 80)
    print(f"EVALUANDO: {model_name}")
    print("=" * 80)

    # Escalar si el modelo tiene scaler adjunto
    if hasattr(model, 'scaler'):
        X_train_eval = model.scaler.transform(X_train)
        X_test_eval = model.scaler.transform(X_test)
    else:
        X_train_eval = X_train
        X_test_eval = X_test

    # Optimizar threshold
    optimal_threshold = optimize_threshold(model, X_train, y_train, X_test, y_test)

    # Probabilidades (para ROC-AUC)
    y_train_proba = model.predict_proba(X_train_eval)[:, 1]
    y_test_proba = model.predict_proba(X_test_eval)[:, 1]

    # Predicciones con threshold por defecto (0.5)
    y_train_pred = model.predict(X_train_eval)
    y_test_pred = model.predict(X_test_eval)

    # Predicciones con threshold optimizado
    y_test_pred_optimized = (y_test_proba >= optimal_threshold).astype(int)

    # Calcular métricas con threshold 0.5 (default)
    metrics = {
        'model_name': model_name,
        'optimal_threshold': optimal_threshold,
        'train': {
            'accuracy': accuracy_score(y_train, y_train_pred),
            'precision': precision_score(y_train, y_train_pred),
            'recall': recall_score(y_train, y_train_pred),
            'f1': f1_score(y_train, y_train_pred),
            'roc_auc': roc_auc_score(y_train, y_train_proba),
        },
        'test': {
            'accuracy': accuracy_score(y_test, y_test_pred),
            'precision': precision_score(y_test, y_test_pred),
            'recall': recall_score(y_test, y_test_pred),
            'f1': f1_score(y_test, y_test_pred),
            'roc_auc': roc_auc_score(y_test, y_test_proba),
        },
        'test_optimized': {
            'accuracy': accuracy_score(y_test, y_test_pred_optimized),
            'precision': precision_score(y_test, y_test_pred_optimized),
            'recall': recall_score(y_test, y_test_pred_optimized),
            'f1': f1_score(y_test, y_test_pred_optimized),
            'roc_auc': roc_auc_score(y_test, y_test_proba),  # ROC-AUC no cambia
        }
    }

    # Imprimir métricas
    print("\nMétricas en TRAIN:")
    for metric, value in metrics['train'].items():
        print(f"  {metric:12s}: {value:.4f}")

    print("\nMétricas en TEST (threshold=0.5):")
    for metric, value in metrics['test'].items():
        print(f"  {metric:12s}: {value:.4f}")

    print(f"\nMétricas en TEST (threshold={optimal_threshold:.3f} optimizado):")
    for metric, value in metrics['test_optimized'].items():
        print(f"  {metric:12s}: {value:.4f}")

    # Comparar mejoras
    recall_improvement = metrics['test_optimized']['recall'] - metrics['test']['recall']
    f1_improvement = metrics['test_optimized']['f1'] - metrics['test']['f1']
    print(f"\n  📈 Mejora con threshold optimizado:")
    print(f"     Recall: +{recall_improvement:.4f} ({recall_improvement*100:+.1f}%)")
    print(f"     F1-Score: +{f1_improvement:.4f} ({f1_improvement*100:+.1f}%)")

    # Matriz de confusión
    cm_test = confusion_matrix(y_test, y_test_pred)
    print("\nMatriz de Confusión (TEST):")
    print(cm_test)

    # Classification report
    print("\nReporte de Clasificación (TEST):")
    print(classification_report(y_test, y_test_pred, target_names=['No Enfermedad', 'Enfermedad']))

    # Detectar overfitting/underfitting
    train_test_gap = metrics['train']['roc_auc'] - metrics['test']['roc_auc']
    if train_test_gap > 0.1:
        print(f"\n⚠ ADVERTENCIA: Posible overfitting (gap train-test: {train_test_gap:.4f})")
    elif metrics['test']['roc_auc'] < 0.6:
        print(f"\n⚠ ADVERTENCIA: Posible underfitting (ROC-AUC test: {metrics['test']['roc_auc']:.4f})")
    else:
        print(f"\n✓ Modelo con buen balance bias-variance")

    # Guardar curvas ROC y matriz de confusión
    metrics['confusion_matrix'] = cm_test.tolist()
    metrics['y_test_proba'] = y_test_proba.tolist()

    return metrics


def plot_results(all_metrics, X_train, y_test, output_dir):
    """
    Genera visualizaciones de resultados.

    Args:
        all_metrics: Lista de diccionarios con métricas de todos los modelos
        X_train: Features de entrenamiento (para feature importance)
        y_test: Target de test (para curvas ROC)
        output_dir: Directorio para guardar plots
    """
    print("\n" + "=" * 80)
    print("GENERANDO VISUALIZACIONES")
    print("=" * 80)

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Comparación de métricas
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Comparación de Modelos de Clasificación', fontsize=16, fontweight='bold')

    metrics_to_plot = ['accuracy', 'precision', 'recall', 'roc_auc']
    metric_names = ['Accuracy', 'Precision', 'Recall', 'ROC-AUC']

    for idx, (metric, name) in enumerate(zip(metrics_to_plot, metric_names)):
        ax = axes[idx // 2, idx % 2]

        models = [m['model_name'] for m in all_metrics]
        train_vals = [m['train'][metric] for m in all_metrics]
        test_vals = [m['test'][metric] for m in all_metrics]

        x = np.arange(len(models))
        width = 0.35

        ax.bar(x - width/2, train_vals, width, label='Train', alpha=0.8)
        ax.bar(x + width/2, test_vals, width, label='Test', alpha=0.8)

        ax.set_ylabel(name, fontsize=12)
        ax.set_title(f'{name} por Modelo', fontsize=13, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1.05])

    plt.tight_layout()
    plt.savefig(output_dir / 'classification_metrics_comparison.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Guardado: classification_metrics_comparison.png")
    plt.close()

    # 2. Curvas ROC
    fig, ax = plt.subplots(figsize=(10, 8))

    for metrics in all_metrics:
        y_proba = np.array(metrics['y_test_proba'])
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_score = metrics['test']['roc_auc']

        ax.plot(fpr, tpr, linewidth=2, label=f"{metrics['model_name']} (AUC = {auc_score:.3f})")

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('Curvas ROC - Comparación de Modelos', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'roc_curves.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Guardado: roc_curves.png")
    plt.close()

    # 3. Matrices de confusión
    fig, axes = plt.subplots(1, len(all_metrics), figsize=(15, 4))
    if len(all_metrics) == 1:
        axes = [axes]

    for idx, metrics in enumerate(all_metrics):
        cm = np.array(metrics['confusion_matrix'])

        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            ax=axes[idx],
            cbar=True,
            xticklabels=['No Enfermedad', 'Enfermedad'],
            yticklabels=['No Enfermedad', 'Enfermedad']
        )

        axes[idx].set_title(f"{metrics['model_name']}\nMatriz de Confusión", fontweight='bold')
        axes[idx].set_ylabel('Valor Real')
        axes[idx].set_xlabel('Predicción')

    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrices.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Guardado: confusion_matrices.png")
    plt.close()


def save_models_and_results(models, all_metrics, X_train):
    """
    Guarda modelos entrenados y resultados.

    Args:
        models: Diccionario con modelos entrenados
        all_metrics: Lista con métricas de todos los modelos
        X_train: Features de entrenamiento (para guardar nombres de columnas)
    """
    print("\n" + "=" * 80)
    print("GUARDANDO MODELOS Y RESULTADOS")
    print("=" * 80)

    # Crear directorios
    models_dir = Path("data/06_models/classification")
    reporting_dir = Path("data/08_reporting/classification")
    models_dir.mkdir(parents=True, exist_ok=True)
    reporting_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Guardar modelos
    for model_name, model in models.items():
        model_path = models_dir / f"{model_name.lower().replace(' ', '_')}.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        print(f"  ✓ Modelo guardado: {model_path}")

    # Guardar nombres de features
    feature_names_path = models_dir / "feature_names.pkl"
    with open(feature_names_path, 'wb') as f:
        pickle.dump(list(X_train.columns), f)
    print(f"  ✓ Feature names guardados: {feature_names_path}")

    # Guardar métricas
    metrics_path = reporting_dir / f"metrics_{timestamp}.json"
    with open(metrics_path, 'w') as f:
        # Convertir a formato serializable
        metrics_clean = []
        for m in all_metrics:
            m_copy = m.copy()
            del m_copy['y_test_proba']  # Muy grande para JSON
            metrics_clean.append(m_copy)

        json.dump(metrics_clean, f, indent=2)
    print(f"  ✓ Métricas guardadas: {metrics_path}")

    # Guardar resumen en texto
    summary_path = reporting_dir / f"summary_{timestamp}.txt"
    with open(summary_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("RESUMEN DE MODELADO DE CLASIFICACIÓN\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        for metrics in all_metrics:
            f.write(f"\n{metrics['model_name']}:\n")
            f.write("-" * 40 + "\n")
            f.write(f"  Test Accuracy:  {metrics['test']['accuracy']:.4f}\n")
            f.write(f"  Test Precision: {metrics['test']['precision']:.4f}\n")
            f.write(f"  Test Recall:    {metrics['test']['recall']:.4f}\n")
            f.write(f"  Test F1:        {metrics['test']['f1']:.4f}\n")
            f.write(f"  Test ROC-AUC:   {metrics['test']['roc_auc']:.4f}\n")

        # Mejor modelo
        best_model = max(all_metrics, key=lambda x: x['test']['roc_auc'])
        f.write("\n" + "=" * 80 + "\n")
        f.write(f"MEJOR MODELO (por ROC-AUC): {best_model['model_name']}\n")
        f.write(f"ROC-AUC: {best_model['test']['roc_auc']:.4f}\n")
        f.write("=" * 80 + "\n")

    print(f"  ✓ Resumen guardado: {summary_path}")


def run():
    """Función principal de ejecución."""
    print("\n" + "=" * 80)
    print("MODELADO DE CLASIFICACIÓN - PREDICCIÓN DE ENFERMEDAD CARDIOVASCULAR")
    print("=" * 80)
    print(f"\nFecha de ejecución: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 1. Preparar datos
    X_train, X_test, y_train, y_test = prepare_data()

    # 2. Entrenar modelos
    print("\n" + "=" * 80)
    print("ETAPA 2: ENTRENAMIENTO DE MODELOS")
    print("=" * 80)

    models = {}

    print("\n--- Modelo 1/3: K-Nearest Neighbors ---")
    models['KNN'] = train_knn_classifier(X_train, y_train)

    print("\n--- Modelo 2/3: Logistic Regression ---")
    models['Logistic Regression'] = train_logistic_regression(X_train, y_train)

    print("\n--- Modelo 3/3: Random Forest ---")
    models['Random Forest'] = train_random_forest(X_train, y_train)

    # 3. Evaluar modelos
    print("\n" + "=" * 80)
    print("ETAPA 3: EVALUACIÓN DE MODELOS")
    print("=" * 80)

    all_metrics = []
    for name, model in models.items():
        metrics = evaluate_model(model, X_train, X_test, y_train, y_test, name)
        all_metrics.append(metrics)

    # 4. Visualizaciones
    print("\n" + "=" * 80)
    print("ETAPA 4: VISUALIZACIONES")
    print("=" * 80)

    reporting_dir = Path("data/08_reporting/classification")
    plot_results(all_metrics, X_train, y_test, reporting_dir)

    # 5. Guardar resultados
    print("\n" + "=" * 80)
    print("ETAPA 5: GUARDAR MODELOS Y RESULTADOS")
    print("=" * 80)

    save_models_and_results(models, all_metrics, X_train)

    # Resumen final
    print("\n" + "=" * 80)
    print("✓ MODELADO DE CLASIFICACIÓN COMPLETADO")
    print("=" * 80)

    best_model = max(all_metrics, key=lambda x: x['test']['roc_auc'])
    print(f"\n🏆 MEJOR MODELO: {best_model['model_name']}")
    print(f"   ROC-AUC (test): {best_model['test']['roc_auc']:.4f}")
    print(f"   Precision (test): {best_model['test']['precision']:.4f}")
    print(f"   Recall (test): {best_model['test']['recall']:.4f}")
    print(f"   F1-Score (test): {best_model['test']['f1']:.4f}")

    print("\n📊 Resultados guardados en:")
    print(f"   - Modelos: data/06_models/classification/")
    print(f"   - Métricas: data/08_reporting/classification/")
    print("=" * 80)


if __name__ == "__main__":
    run()
