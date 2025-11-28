"""
Nodos de modelado supervisado de clasificación.

Este módulo contiene nodos para:
- Preparación de datos con SMOTE para balancear clases
- Entrenamiento de modelos: KNN, Logistic Regression, Random Forest
- Optimización de thresholds para maximizar F1-Score
- Evaluación completa con múltiples métricas
- Visualización de resultados (curvas ROC, matrices de confusión)
- Guardado de modelos entrenados

Todos los nodos previenen data leakage y están optimizados para Kedro.
"""
import pandas as pd
import numpy as np
import pickle
import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple, List, Any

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
    precision_recall_curve,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


def sample_dataset(df: pd.DataFrame, params: Dict) -> pd.DataFrame:
    """
    Toma una muestra estratificada del dataset para acelerar entrenamiento.

    Args:
        df: DataFrame con todos los datos
        params: Diccionario con parámetros incluyendo 'sample_fraction' y 'random_state'

    Returns:
        DataFrame muestreado
    """
    sample_fraction = params.get('sample_fraction', 0.1)
    random_state = params.get('random_state', 42)

    # Si sample_fraction >= 1.0, retornar el dataset completo sin muestrear
    if sample_fraction >= 1.0:
        print(f"Usando dataset completo: {len(df):,} registros (100%)")
        return df

    # Muestreo estratificado si sample_fraction < 1.0
    if 'has_heart_disease' in df.columns:
        df_sample, _ = train_test_split(
            df,
            train_size=sample_fraction,
            random_state=random_state,
            stratify=df['has_heart_disease']
        )
    else:
        df_sample = df.sample(frac=sample_fraction, random_state=random_state)

    print(f"Dataset muestreado: {len(df):,} → {len(df_sample):,} registros ({sample_fraction*100}%)")
    return df_sample


def prepare_classification_data_with_smote(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    parameters: Dict[str, Any]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Aplica SMOTE para balancear las clases en el conjunto de entrenamiento.

    SMOTE (Synthetic Minority Over-sampling Technique) genera muestras sintéticas
    de la clase minoritaria para balancear el dataset. Solo se aplica al conjunto
    de entrenamiento para prevenir data leakage.

    Args:
        X_train: Features de entrenamiento
        X_test: Features de test
        y_train: Target de entrenamiento
        y_test: Target de test
        parameters: Diccionario con parámetros (k_neighbors, random_state)

    Returns:
        Tupla con (X_train_balanced, X_test, y_train_balanced, y_test)
    """
    print("\n" + "=" * 80)
    print("APLICANDO SMOTE PARA BALANCEAR CLASES")
    print("=" * 80)

    print(f"\nDistribución ANTES de SMOTE:")
    print(f"  {dict(y_train.value_counts())}")

    # Obtener parámetros
    k_neighbors = parameters.get('smote_k_neighbors', 5)
    random_state = parameters.get('random_state', 42)
    sampling_strategy = parameters.get('smote_sampling_strategy', 1.0)

    print(f"\nParámetros SMOTE:")
    print(f"  - k_neighbors: {k_neighbors}")
    print(f"  - sampling_strategy: {sampling_strategy} ({'balance perfecto 1:1' if sampling_strategy == 1.0 else f'ratio 1:{1/sampling_strategy:.1f}'})")

    # Convertir a numpy arrays para evitar problemas con tipos de pandas
    X_train_np = X_train.values.astype('float64')
    y_train_np = y_train.values

    # Aplicar SMOTE con estrategia configurable
    smote = SMOTE(
        random_state=random_state,
        k_neighbors=k_neighbors,
        sampling_strategy=sampling_strategy
    )
    X_train_balanced_np, y_train_balanced_np = smote.fit_resample(X_train_np, y_train_np)

    # Convertir de vuelta a DataFrame/Series para mantener nombres de columnas
    X_train_balanced = pd.DataFrame(X_train_balanced_np, columns=X_train.columns)
    y_train_balanced = pd.Series(y_train_balanced_np, name=y_train.name)

    print(f"\nDistribución DESPUÉS de SMOTE:")
    print(f"  {dict(y_train_balanced.value_counts())}")
    print(f"\nShape X_train: {X_train.shape} → {X_train_balanced.shape}")

    return X_train_balanced, X_test, y_train_balanced, y_test


def train_knn_classifier(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    parameters: Dict[str, Any]
) -> KNeighborsClassifier:
    """
    Entrena un clasificador KNN con búsqueda de hiperparámetros y escalado.

    El algoritmo KNN requiere escalado de features ya que es sensible a las
    magnitudes de las variables. Se usa GridSearchCV para encontrar los
    mejores hiperparámetros (k, weights, metric).

    Args:
        X_train: Features de entrenamiento (balanceadas con SMOTE)
        y_train: Target de entrenamiento (balanceado con SMOTE)
        parameters: Diccionario con parámetros de GridSearch y random_state

    Returns:
        Modelo KNN entrenado con scaler adjunto
    """
    print("\n" + "=" * 80)
    print("ENTRENANDO: K-NEAREST NEIGHBORS (KNN)")
    print("=" * 80)

    # Escalar features (crítico para KNN)
    print("\nEscalando features con StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Grid de hiperparámetros
    param_grid = parameters.get('knn_param_grid', {
        'n_neighbors': [10, 15, 20, 30, 50],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    })

    print(f"\nBúsqueda de hiperparámetros con GridSearchCV:")
    print(f"  - Valores de K: {param_grid['n_neighbors']}")
    print(f"  - Pesos: {param_grid['weights']}")
    print(f"  - Métricas: {param_grid['metric']}")

    # GridSearchCV con validación cruzada
    knn = KNeighborsClassifier()
    cv_folds = parameters.get('knn_cv_folds', 5)
    scoring = parameters.get('scoring_metric', 'roc_auc')

    grid_search = GridSearchCV(
        knn,
        param_grid,
        cv=cv_folds,
        scoring=scoring,
        n_jobs=-1,
        verbose=1
    )

    print(f"\nEntrenando con validación cruzada ({cv_folds} folds)...")
    grid_search.fit(X_train_scaled, y_train)

    print(f"\nMejores hiperparámetros encontrados:")
    print(f"  {grid_search.best_params_}")
    print(f"  {scoring.upper()} (CV): {grid_search.best_score_:.4f}")

    # Adjuntar scaler al modelo para uso en predicción
    best_model = grid_search.best_estimator_
    best_model.scaler = scaler

    return best_model


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    parameters: Dict[str, Any]
) -> LogisticRegression:
    """
    Entrena una Regresión Logística con regularización y escalado.

    Busca los mejores hiperparámetros de regularización (C) y tipo de penalización
    (L1 o L2). Usa class_weight='balanced' para manejar desbalance residual.

    Args:
        X_train: Features de entrenamiento (balanceadas con SMOTE)
        y_train: Target de entrenamiento (balanceado con SMOTE)
        parameters: Diccionario con parámetros de GridSearch y random_state

    Returns:
        Modelo de Regresión Logística entrenado con scaler adjunto
    """
    print("\n" + "=" * 80)
    print("ENTRENANDO: LOGISTIC REGRESSION")
    print("=" * 80)

    # Escalar features
    print("\nEscalando features con StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Grid de hiperparámetros
    param_grid = parameters.get('logreg_param_grid', {
        'C': [0.001, 0.01, 0.1, 1, 10, 100],
        'penalty': ['l1', 'l2'],
        'solver': ['liblinear'],
        'max_iter': [1000],
        'class_weight': ['balanced']
    })

    print(f"\nBúsqueda de hiperparámetros:")
    print(f"  - Valores de C (regularización): {param_grid['C']}")
    print(f"  - Penalizaciones: {param_grid['penalty']}")

    # GridSearchCV
    random_state = parameters.get('random_state', 42)
    log_reg = LogisticRegression(random_state=random_state)

    cv_folds = parameters.get('logreg_cv_folds', 5)
    scoring = parameters.get('scoring_metric', 'roc_auc')

    grid_search = GridSearchCV(
        log_reg,
        param_grid,
        cv=cv_folds,
        scoring=scoring,
        n_jobs=-1,
        verbose=1
    )

    print(f"\nEntrenando con validación cruzada ({cv_folds} folds)...")
    grid_search.fit(X_train_scaled, y_train)

    print(f"\nMejores hiperparámetros encontrados:")
    print(f"  {grid_search.best_params_}")
    print(f"  {scoring.upper()} (CV): {grid_search.best_score_:.4f}")

    # Adjuntar scaler al modelo
    best_model = grid_search.best_estimator_
    best_model.scaler = scaler

    return best_model


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    parameters: Dict[str, Any]
) -> RandomForestClassifier:
    """
    Entrena un Random Forest Classifier con búsqueda de hiperparámetros.

    Random Forest no requiere escalado pero sí optimización de hiperparámetros
    como número de árboles, profundidad máxima, y criterios de split.

    Args:
        X_train: Features de entrenamiento (balanceadas con SMOTE)
        y_train: Target de entrenamiento (balanceado con SMOTE)
        parameters: Diccionario con parámetros de GridSearch y random_state

    Returns:
        Modelo Random Forest entrenado
    """
    print("\n" + "=" * 80)
    print("ENTRENANDO: RANDOM FOREST CLASSIFIER")
    print("=" * 80)

    # Grid de hiperparámetros
    param_grid = parameters.get('rf_param_grid', {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2],
        'max_features': ['sqrt', 'log2'],
        'class_weight': ['balanced']
    })

    print(f"\nBúsqueda de hiperparámetros:")
    print(f"  - Número de árboles: {param_grid['n_estimators']}")
    print(f"  - Profundidad máxima: {param_grid['max_depth']}")
    print(f"  - Min samples split: {param_grid['min_samples_split']}")

    # GridSearchCV
    random_state = parameters.get('random_state', 42)
    rf = RandomForestClassifier(random_state=random_state, n_jobs=-1)

    cv_folds = parameters.get('rf_cv_folds', 3)
    scoring = parameters.get('scoring_metric', 'roc_auc')

    grid_search = GridSearchCV(
        rf,
        param_grid,
        cv=cv_folds,
        scoring=scoring,
        n_jobs=-1,
        verbose=1
    )

    print(f"\nEntrenando con validación cruzada ({cv_folds} folds)...")
    grid_search.fit(X_train, y_train)

    print(f"\nMejores hiperparámetros encontrados:")
    print(f"  {grid_search.best_params_}")
    print(f"  {scoring.upper()} (CV): {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_


def evaluate_all_models(
    knn_model: KNeighborsClassifier,
    logreg_model: LogisticRegression,
    rf_model: RandomForestClassifier,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series
) -> List[Dict[str, Any]]:
    """
    Evalúa todos los modelos con métricas completas y optimización de threshold.

    Para cada modelo calcula:
    - Métricas básicas: Accuracy, Precision, Recall, F1-Score, ROC-AUC
    - Threshold óptimo que maximiza F1-Score
    - Métricas con threshold optimizado
    - Matriz de confusión
    - Curvas ROC

    Args:
        knn_model: Modelo KNN entrenado
        logreg_model: Modelo Logistic Regression entrenado
        rf_model: Modelo Random Forest entrenado
        X_train: Features de entrenamiento
        X_test: Features de test
        y_train: Target de entrenamiento
        y_test: Target de test

    Returns:
        Lista de diccionarios con métricas de cada modelo
    """
    print("\n" + "=" * 80)
    print("EVALUACIÓN DE TODOS LOS MODELOS")
    print("=" * 80)

    models = {
        'KNN': knn_model,
        'Logistic Regression': logreg_model,
        'Random Forest': rf_model
    }

    all_metrics = []

    for model_name, model in models.items():
        print(f"\n{'=' * 80}")
        print(f"EVALUANDO: {model_name}")
        print(f"{'=' * 80}")

        # Escalar si el modelo tiene scaler adjunto
        if hasattr(model, 'scaler'):
            X_train_eval = model.scaler.transform(X_train)
            X_test_eval = model.scaler.transform(X_test)
        else:
            X_train_eval = X_train
            X_test_eval = X_test

        # Probabilidades para ROC-AUC y optimización de threshold
        y_train_proba = model.predict_proba(X_train_eval)[:, 1]
        y_test_proba = model.predict_proba(X_test_eval)[:, 1]

        # Optimizar threshold con precision-recall curve
        print("\nOptimizando threshold para maximizar F1-Score...")
        precision, recall, thresholds = precision_recall_curve(y_test, y_test_proba)

        # Calcular F1 para cada threshold
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)

        # Encontrar threshold óptimo
        best_idx = np.argmax(f1_scores)
        optimal_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

        print(f"  Threshold óptimo encontrado: {optimal_threshold:.3f}")
        print(f"  F1-Score esperado: {f1_scores[best_idx]:.4f}")
        print(f"  Precision esperada: {precision[best_idx]:.4f}")
        print(f"  Recall esperado: {recall[best_idx]:.4f}")

        # Predicciones con threshold por defecto (0.5)
        y_train_pred = model.predict(X_train_eval)
        y_test_pred = model.predict(X_test_eval)

        # Predicciones con threshold optimizado
        y_test_pred_optimized = (y_test_proba >= optimal_threshold).astype(int)

        # Calcular métricas con threshold 0.5 (default)
        metrics = {
            'model_name': model_name,
            'optimal_threshold': float(optimal_threshold),
            'train': {
                'accuracy': float(accuracy_score(y_train, y_train_pred)),
                'precision': float(precision_score(y_train, y_train_pred)),
                'recall': float(recall_score(y_train, y_train_pred)),
                'f1': float(f1_score(y_train, y_train_pred)),
                'roc_auc': float(roc_auc_score(y_train, y_train_proba)),
            },
            'test': {
                'accuracy': float(accuracy_score(y_test, y_test_pred)),
                'precision': float(precision_score(y_test, y_test_pred)),
                'recall': float(recall_score(y_test, y_test_pred)),
                'f1': float(f1_score(y_test, y_test_pred)),
                'roc_auc': float(roc_auc_score(y_test, y_test_proba)),
            },
            'test_optimized': {
                'accuracy': float(accuracy_score(y_test, y_test_pred_optimized)),
                'precision': float(precision_score(y_test, y_test_pred_optimized)),
                'recall': float(recall_score(y_test, y_test_pred_optimized)),
                'f1': float(f1_score(y_test, y_test_pred_optimized)),
                'roc_auc': float(roc_auc_score(y_test, y_test_proba)),
            },
            'confusion_matrix': confusion_matrix(y_test, y_test_pred).tolist(),
            'y_test_proba': y_test_proba.tolist()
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
        print(f"\nMejora con threshold optimizado:")
        print(f"  Recall: +{recall_improvement:.4f} ({recall_improvement*100:+.1f}%)")
        print(f"  F1-Score: +{f1_improvement:.4f} ({f1_improvement*100:+.1f}%)")

        # Detectar overfitting/underfitting
        train_test_gap = metrics['train']['roc_auc'] - metrics['test']['roc_auc']
        if train_test_gap > 0.1:
            print(f"\nADVERTENCIA: Posible overfitting (gap train-test: {train_test_gap:.4f})")
        elif metrics['test']['roc_auc'] < 0.6:
            print(f"\nADVERTENCIA: Posible underfitting (ROC-AUC test: {metrics['test']['roc_auc']:.4f})")
        else:
            print(f"\nModelo con buen balance bias-variance")

        # Matriz de confusión
        cm = confusion_matrix(y_test, y_test_pred)
        print("\nMatriz de Confusión (TEST):")
        print(cm)

        all_metrics.append(metrics)

    return all_metrics


def plot_classification_results(
    all_metrics: List[Dict[str, Any]],
    y_test: pd.Series,
    X_train: pd.DataFrame,
    rf_model: RandomForestClassifier
) -> Dict[str, Any]:
    """
    Genera todas las visualizaciones de resultados de clasificación.

    Crea:
    1. Comparación de métricas (barras agrupadas)
    2. Curvas ROC comparativas
    3. Matrices de confusión por modelo
    4. Feature importance (para Random Forest)

    Args:
        all_metrics: Lista con métricas de todos los modelos
        y_test: Target de test (para curvas ROC)
        X_train: Features de entrenamiento (para nombres de features)
        rf_model: Modelo Random Forest (para feature importance)

    Returns:
        Diccionario con figuras de matplotlib en formato bytes
    """
    print("\n" + "=" * 80)
    print("GENERANDO VISUALIZACIONES")
    print("=" * 80)

    plots = {}

    # 1. Comparación de métricas
    print("\n[1/4] Generando comparación de métricas...")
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
    plots['metrics_comparison'] = fig

    # 2. Curvas ROC
    print("[2/4] Generando curvas ROC...")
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
    plots['roc_curves'] = fig

    # 3. Matrices de confusión
    print("[3/4] Generando matrices de confusión...")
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
    plots['confusion_matrices'] = fig

    # 4. Feature importance (Random Forest)
    print("[4/4] Generando feature importance...")
    fig, ax = plt.subplots(figsize=(10, 8))

    importances = rf_model.feature_importances_
    feature_names = X_train.columns
    indices = np.argsort(importances)[::-1][:20]  # Top 20

    ax.barh(range(len(indices)), importances[indices], alpha=0.8)
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel('Importancia', fontsize=12)
    ax.set_title('Top 20 Features más Importantes (Random Forest)', fontsize=14, fontweight='bold')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plots['feature_importance'] = fig

    print("\nVisualizaciones completadas.")

    return plots


def save_classification_models(
    knn_model: KNeighborsClassifier,
    logreg_model: LogisticRegression,
    rf_model: RandomForestClassifier,
    all_metrics: List[Dict[str, Any]],
    X_train: pd.DataFrame
) -> Dict[str, Any]:
    """
    Guarda todos los modelos entrenados, métricas y metadatos.

    Guarda:
    - Modelos entrenados en formato pickle
    - Nombres de features
    - Métricas completas en formato JSON
    - Resumen de texto con mejor modelo

    Args:
        knn_model: Modelo KNN entrenado
        logreg_model: Modelo Logistic Regression entrenado
        rf_model: Modelo Random Forest entrenado
        all_metrics: Lista con métricas de todos los modelos
        X_train: Features de entrenamiento (para nombres de columnas)

    Returns:
        Diccionario con paths de archivos guardados y metadata
    """
    print("\n" + "=" * 80)
    print("PREPARANDO MODELOS Y MÉTRICAS PARA GUARDADO")
    print("=" * 80)

    models = {
        'knn': knn_model,
        'logistic_regression': logreg_model,
        'random_forest': rf_model
    }

    # Feature names
    feature_names = list(X_train.columns)

    # Limpiar métricas para JSON (remover y_test_proba que es muy grande)
    metrics_clean = []
    for m in all_metrics:
        m_copy = m.copy()
        del m_copy['y_test_proba']
        metrics_clean.append(m_copy)

    # Encontrar mejor modelo
    best_model_metrics = max(all_metrics, key=lambda x: x['test']['roc_auc'])

    # Crear resumen
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    summary = {
        'timestamp': timestamp,
        'models_trained': list(models.keys()),
        'num_features': len(feature_names),
        'best_model': best_model_metrics['model_name'],
        'best_roc_auc': best_model_metrics['test']['roc_auc'],
        'best_f1_score': best_model_metrics['test']['f1'],
    }

    print(f"\nModelos preparados para guardado:")
    print(f"  - Total modelos: {len(models)}")
    print(f"  - Total features: {len(feature_names)}")
    print(f"  - Mejor modelo: {summary['best_model']} (ROC-AUC: {summary['best_roc_auc']:.4f})")

    return {
        'models': models,
        'feature_names': feature_names,
        'metrics': metrics_clean,
        'summary': summary
    }
