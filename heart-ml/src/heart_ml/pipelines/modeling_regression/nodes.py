"""
Nodos de modelado supervisado de regresión.

Este módulo contiene nodos para:
- Preparación de datos para regresión (variables continuas)
- Detección y manejo de outliers (IQR y Z-score)
- Entrenamiento de modelos: KNN, Ridge, Random Forest
- Evaluación completa con múltiples métricas (RMSE, MAE, R², MAPE)
- Visualización de resultados (scatter plots, residuos, diagnósticos)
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
from scipy import stats

# Modelos de regresión
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

# Herramientas de evaluación
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    mean_absolute_percentage_error,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler


def sample_dataset(df: pd.DataFrame, params: Dict) -> pd.DataFrame:
    """
    Toma una muestra aleatoria del dataset para acelerar entrenamiento.

    Args:
        df: DataFrame con todos los datos
        params: Diccionario con parámetros incluyendo 'sample_fraction' y 'random_state'

    Returns:
        DataFrame muestreado
    """
    sample_fraction = params.get('sample_fraction', 0.1)
    random_state = params.get('random_state', 42)

    df_sample, _ = train_test_split(
        df,
        train_size=sample_fraction,
        random_state=random_state
    )

    print(f"Dataset muestreado: {len(df):,} → {len(df_sample):,} registros ({sample_fraction*100}%)")
    return df_sample


def prepare_regression_data(
    df: pd.DataFrame,
    params: Dict[str, Any]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Prepara datos para regresión: separa features y target, y divide en train/test.

    Incluye:
    - Filtro de datos REALES (no imputados) para presión arterial
    - Exclusión de variables relacionadas para prevenir data leakage
    - Codificación de variables categóricas mediante One-Hot Encoding

    Args:
        df: DataFrame con features y target
        params: Diccionario con 'target_col', 'test_size', 'random_state'

    Returns:
        Tupla (X_train, X_test, y_train, y_test)
    """
    print("\n" + "=" * 80)
    print("PREPARANDO DATOS PARA REGRESIÓN")
    print("=" * 80)

    target_col = params.get('target_col', 'systolic_bp')
    test_size = params.get('test_size', 0.2)
    random_state = params.get('random_state', 42)

    # Verificar que el target existe
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' no encontrada en el DataFrame")

    # Filtrar solo registros que tienen el target
    df_reg = df.dropna(subset=[target_col]).copy()
    print(f"\nRegistros con {target_col} disponible: {len(df_reg):,}")

    # FILTRO CRÍTICO: Usar solo datos REALES de presión arterial (no imputados)
    if ('bp' in target_col or 'pressure' in target_col):
        imputation_flags = ['systolic_bp_was_imputed', 'diastolic_bp_was_imputed']
        available_flags = [flag for flag in imputation_flags if flag in df_reg.columns]

        if available_flags:
            print(f"\nAPLICANDO FILTRO: Solo datos REALES de presión arterial")
            original_size = len(df_reg)

            # Filtrar registros donde NO fue imputado (flag == 0)
            for flag in available_flags:
                df_reg = df_reg[df_reg[flag] == 0].copy()

            filtered_size = len(df_reg)
            removed_count = original_size - filtered_size
            removed_pct = (removed_count / original_size * 100) if original_size > 0 else 0

            print(f"   Tamaño original: {original_size:,}")
            print(f"   Registros removidos (imputados): {removed_count:,} ({removed_pct:.1f}%)")
            print(f"   Registros con datos reales: {filtered_size:,} ({100-removed_pct:.1f}%)")

            if filtered_size < 1000:
                print(f"   ADVERTENCIA: Sample size pequeño (<1000 registros)")

    # Separar features y target - PREVENIR DATA LEAKAGE
    exclude_cols = ['has_heart_disease', 'dataset_source', target_col]

    # Excluir flags de imputación de las features
    exclude_cols.extend([col for col in df_reg.columns if col.endswith('_was_imputed')])

    # Excluir variables relacionadas con el target para prevenir data leakage
    if 'bp' in target_col or 'pressure' in target_col:
        # No usar otras variables de presión como features
        exclude_cols.extend([
            'systolic_bp', 'diastolic_bp', 'bp_ratio',
            'mean_arterial_pressure', 'pulse_pressure',
            'hypertension_category', 'has_hypertension',
            'age_systolic_interaction'  # Interacción que usa systolic_bp
        ])
        print(f"\nExcluyendo variables de presión arterial para evitar data leakage")

    elif 'bmi' in target_col.lower():
        # No usar BMI ni variables derivadas como features
        exclude_cols.extend([
            'bmi', 'bmi_category', 'is_obese',
            'bmi_age_interaction',  # Interacción que usa BMI
            'waist_height_ratio'  # Derivada de medidas corporales
        ])
        print(f"\nExcluyendo variables de BMI para evitar data leakage")

    feature_cols = [col for col in df_reg.columns if col not in exclude_cols]

    X = df_reg[feature_cols].copy()
    y = df_reg[target_col].copy()

    print(f"\nShape inicial: X={X.shape}, y={y.shape}")
    print(f"Target statistics: mean={y.mean():.2f}, std={y.std():.2f}, min={y.min():.2f}, max={y.max():.2f}")

    # One-hot encoding de variables categóricas
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    if categorical_cols:
        print(f"\nAplicando one-hot encoding a {len(categorical_cols)} variables categóricas")
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
        print(f"Shape después de encoding: {X.shape}")

    # Limpieza final de NaNs
    print("\nLimpieza final de valores faltantes...")
    nan_counts_before = X.isna().sum().sum()
    X = X.fillna(0)
    print(f"  NaNs eliminados: {nan_counts_before:,}")

    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state
    )

    print(f"\nSplit completado:")
    print(f"  Train: X={X_train.shape}, y={y_train.shape}")
    print(f"  Test:  X={X_test.shape}, y={y_test.shape}")

    return X_train, X_test, y_train, y_test


def detect_and_handle_outliers(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    parameters: Dict[str, Any]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Detecta y maneja outliers en la variable objetivo utilizando IQR o Z-score.

    Solo se remueven outliers del conjunto de entrenamiento para prevenir data leakage.

    Args:
        X_train: Features de entrenamiento
        X_test: Features de prueba
        y_train: Variable objetivo de entrenamiento
        y_test: Variable objetivo de prueba
        parameters: Diccionario con 'outlier_method' ('iqr' o 'zscore') y 'outlier_threshold'

    Returns:
        Tupla (X_train_clean, X_test, y_train_clean, y_test)
    """
    print("\n" + "=" * 80)
    print("DETECCIÓN Y MANEJO DE OUTLIERS")
    print("=" * 80)

    method = parameters.get('outlier_method', 'iqr')
    threshold = parameters.get('outlier_threshold', 2.5)

    print(f"\nMétodo de detección: {method.upper()}")
    print(f"Tamaño original train: {len(y_train):,}")

    if method == 'iqr':
        # Método del rango intercuartílico
        Q1 = y_train.quantile(0.25)
        Q3 = y_train.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR

        mask = (y_train >= lower_bound) & (y_train <= upper_bound)

        print(f"IQR: {IQR:.2f}")
        print(f"Límites: [{lower_bound:.2f}, {upper_bound:.2f}]")

    else:  # zscore
        # Método del Z-score
        z_scores = np.abs(stats.zscore(y_train))
        mask = z_scores < threshold

        print(f"Threshold Z-score: {threshold}")

    outliers_count = (~mask).sum()
    outliers_pct = (outliers_count / len(y_train)) * 100

    print(f"Outliers detectados: {outliers_count:,} ({outliers_pct:.2f}%)")

    # Filtrar outliers solo del conjunto de entrenamiento
    X_train_clean = X_train[mask]
    y_train_clean = y_train[mask]

    print(f"Tamaño limpio train: {len(y_train_clean):,}")

    return X_train_clean, X_test, y_train_clean, y_test


def train_knn_regressor(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    parameters: Dict[str, Any]
) -> KNeighborsRegressor:
    """
    Entrena un regresor KNN con búsqueda de hiperparámetros y escalado.

    El algoritmo KNN requiere escalado de features ya que es sensible a las
    magnitudes de las variables. Se usa RobustScaler (robusto a outliers) y
    GridSearchCV para encontrar los mejores hiperparámetros.

    Args:
        X_train: Features de entrenamiento (sin outliers)
        y_train: Target de entrenamiento (sin outliers)
        parameters: Diccionario con parámetros de GridSearch y random_state

    Returns:
        Modelo KNN entrenado con scaler adjunto
    """
    print("\n" + "=" * 80)
    print("ENTRENANDO: K-NEAREST NEIGHBORS REGRESSOR")
    print("=" * 80)

    # Escalar features (crítico para KNN)
    print("\nEscalando features con RobustScaler...")
    scaler = RobustScaler()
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
    knn = KNeighborsRegressor()
    cv_folds = parameters.get('knn_cv_folds', 5)

    grid_search = GridSearchCV(
        knn,
        param_grid,
        cv=cv_folds,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )

    print(f"\nEntrenando con validación cruzada ({cv_folds} folds)...")
    grid_search.fit(X_train_scaled, y_train)

    print(f"\nMejores hiperparámetros encontrados:")
    print(f"  {grid_search.best_params_}")
    print(f"  MSE (CV): {-grid_search.best_score_:.2f}")
    print(f"  RMSE (CV): {np.sqrt(-grid_search.best_score_):.2f}")

    # Adjuntar scaler al modelo para uso en predicción
    best_model = grid_search.best_estimator_
    best_model.scaler = scaler

    return best_model


def train_ridge_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    parameters: Dict[str, Any]
) -> Ridge:
    """
    Entrena una regresión Ridge (L2) con búsqueda de hiperparámetros y escalado.

    Ridge aplica regularización L2 para penalizar coeficientes grandes y reducir
    overfitting. El parámetro alpha controla la fuerza de la regularización.

    Args:
        X_train: Features de entrenamiento (sin outliers)
        y_train: Target de entrenamiento (sin outliers)
        parameters: Diccionario con parámetros de GridSearch y random_state

    Returns:
        Modelo Ridge entrenado con scaler adjunto
    """
    print("\n" + "=" * 80)
    print("ENTRENANDO: RIDGE REGRESSION (L2)")
    print("=" * 80)

    # Escalar features
    print("\nEscalando features con RobustScaler...")
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Grid de hiperparámetros
    param_grid = parameters.get('ridge_param_grid', {
        'alpha': [0.001, 0.01, 0.1, 1, 10, 100, 1000]
    })

    print(f"\nBúsqueda de hiperparámetros:")
    print(f"  - Valores de alpha (regularización): {param_grid['alpha']}")

    # GridSearchCV
    random_state = parameters.get('random_state', 42)
    ridge = Ridge(random_state=random_state)

    cv_folds = parameters.get('ridge_cv_folds', 5)

    grid_search = GridSearchCV(
        ridge,
        param_grid,
        cv=cv_folds,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )

    print(f"\nEntrenando con validación cruzada ({cv_folds} folds)...")
    grid_search.fit(X_train_scaled, y_train)

    print(f"\nMejor alpha encontrado:")
    print(f"  {grid_search.best_params_['alpha']}")
    print(f"  MSE (CV): {-grid_search.best_score_:.2f}")
    print(f"  RMSE (CV): {np.sqrt(-grid_search.best_score_):.2f}")

    # Adjuntar scaler al modelo
    best_model = grid_search.best_estimator_
    best_model.scaler = scaler

    return best_model


def train_random_forest_regressor(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    parameters: Dict[str, Any]
) -> RandomForestRegressor:
    """
    Entrena un Random Forest Regressor con búsqueda de hiperparámetros.

    Random Forest es un ensemble de árboles de decisión que reduce varianza mediante
    bootstrap y promediado. No requiere escalado pero sí optimización de hiperparámetros.

    Args:
        X_train: Features de entrenamiento (sin outliers)
        y_train: Target de entrenamiento (sin outliers)
        parameters: Diccionario con parámetros de GridSearch y random_state

    Returns:
        Modelo Random Forest entrenado
    """
    print("\n" + "=" * 80)
    print("ENTRENANDO: RANDOM FOREST REGRESSOR")
    print("=" * 80)

    # Grid de hiperparámetros
    param_grid = parameters.get('rf_param_grid', {
        'n_estimators': [100, 200],
        'max_depth': [10, 15, 20],
        'min_samples_split': [10, 20, 30],
        'min_samples_leaf': [5, 10, 15],
        'max_features': [0.5, 'sqrt']
    })

    print(f"\nBúsqueda de hiperparámetros:")
    print(f"  - Número de árboles: {param_grid['n_estimators']}")
    print(f"  - Profundidad máxima: {param_grid['max_depth']}")
    print(f"  - Min samples split: {param_grid['min_samples_split']}")

    total_combinations = (
        len(param_grid['n_estimators']) *
        len(param_grid['max_depth']) *
        len(param_grid['min_samples_split']) *
        len(param_grid['min_samples_leaf']) *
        len(param_grid['max_features'])
    )
    print(f"\nCombinaciones a probar: {total_combinations}")
    print("ADVERTENCIA: Este proceso puede tardar varios minutos...")

    # GridSearchCV
    random_state = parameters.get('random_state', 42)
    rf = RandomForestRegressor(random_state=random_state, n_jobs=-1)

    cv_folds = parameters.get('rf_cv_folds', 3)

    grid_search = GridSearchCV(
        rf,
        param_grid,
        cv=cv_folds,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )

    print(f"\nEntrenando con validación cruzada ({cv_folds} folds)...")
    grid_search.fit(X_train, y_train)

    print(f"\nMejores hiperparámetros encontrados:")
    print(f"  {grid_search.best_params_}")
    print(f"  MSE (CV): {-grid_search.best_score_:.2f}")
    print(f"  RMSE (CV): {np.sqrt(-grid_search.best_score_):.2f}")

    return grid_search.best_estimator_


def evaluate_all_regression_models(
    knn_model: KNeighborsRegressor,
    ridge_model: Ridge,
    rf_model: RandomForestRegressor,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series
) -> List[Dict[str, Any]]:
    """
    Evalúa todos los modelos de regresión con métricas completas.

    Para cada modelo calcula:
    - RMSE (Root Mean Squared Error)
    - MAE (Mean Absolute Error)
    - R² (Coeficiente de Determinación)
    - MAPE (Mean Absolute Percentage Error)

    Args:
        knn_model: Modelo KNN entrenado
        ridge_model: Modelo Ridge entrenado
        rf_model: Modelo Random Forest entrenado
        X_train: Features de entrenamiento
        X_test: Features de test
        y_train: Target de entrenamiento
        y_test: Target de test

    Returns:
        Lista de diccionarios con métricas de cada modelo
    """
    print("\n" + "=" * 80)
    print("EVALUACIÓN DE TODOS LOS MODELOS DE REGRESIÓN")
    print("=" * 80)

    models = {
        'KNN': knn_model,
        'Ridge': ridge_model,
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

        # Predicciones
        y_train_pred = model.predict(X_train_eval)
        y_test_pred = model.predict(X_test_eval)

        # Calcular métricas
        metrics = {
            'model_name': model_name,
            'train': {
                'rmse': float(np.sqrt(mean_squared_error(y_train, y_train_pred))),
                'mae': float(mean_absolute_error(y_train, y_train_pred)),
                'r2': float(r2_score(y_train, y_train_pred)),
                'mape': float(mean_absolute_percentage_error(y_train, y_train_pred) * 100)
            },
            'test': {
                'rmse': float(np.sqrt(mean_squared_error(y_test, y_test_pred))),
                'mae': float(mean_absolute_error(y_test, y_test_pred)),
                'r2': float(r2_score(y_test, y_test_pred)),
                'mape': float(mean_absolute_percentage_error(y_test, y_test_pred) * 100)
            },
            'predictions': {
                'y_test': y_test.tolist(),
                'y_test_pred': y_test_pred.tolist()
            }
        }

        # Imprimir métricas
        print("\nMétricas en TRAIN:")
        print(f"  RMSE:  {metrics['train']['rmse']:.4f}")
        print(f"  MAE:   {metrics['train']['mae']:.4f}")
        print(f"  R²:    {metrics['train']['r2']:.4f}")
        print(f"  MAPE:  {metrics['train']['mape']:.2f}%")

        print("\nMétricas en TEST:")
        print(f"  RMSE:  {metrics['test']['rmse']:.4f}")
        print(f"  MAE:   {metrics['test']['mae']:.4f}")
        print(f"  R²:    {metrics['test']['r2']:.4f}")
        print(f"  MAPE:  {metrics['test']['mape']:.2f}%")

        # Detectar overfitting/underfitting
        r2_gap = metrics['train']['r2'] - metrics['test']['r2']
        if r2_gap > 0.2:
            print(f"\nADVERTENCIA: Posible overfitting (gap R² train-test: {r2_gap:.4f})")
        elif metrics['test']['r2'] < 0.3:
            print(f"\nADVERTENCIA: Posible underfitting (R² test: {metrics['test']['r2']:.4f})")
        else:
            print(f"\nModelo con buen balance bias-variance")

        all_metrics.append(metrics)

    return all_metrics


def plot_regression_results(
    all_metrics: List[Dict[str, Any]],
    X_train: pd.DataFrame,
    rf_model: RandomForestRegressor,
    parameters: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Genera todas las visualizaciones de resultados de regresión.

    Crea:
    1. Comparación de métricas (barras agrupadas)
    2. Predicciones vs valores reales (scatter)
    3. Análisis de residuos
    4. Diagnósticos detallados del mejor modelo
    5. Feature importance (para Random Forest)

    Args:
        all_metrics: Lista con métricas de todos los modelos
        X_train: Features de entrenamiento (para nombres de features)
        rf_model: Modelo Random Forest (para feature importance)
        parameters: Parámetros de configuración (incluye target_col)

    Returns:
        Diccionario con figuras de matplotlib
    """
    print("\n" + "=" * 80)
    print("GENERANDO VISUALIZACIONES")
    print("=" * 80)

    plots = {}
    target_col = parameters.get('target_col', 'systolic_bp')

    # 1. Comparación de métricas
    print("\n[1/5] Generando comparación de métricas...")
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'Comparación de Modelos de Regresión - Target: {target_col}',
                 fontsize=16, fontweight='bold')

    metrics_to_plot = ['rmse', 'mae', 'r2', 'mape']
    metric_names = ['RMSE', 'MAE', 'R²', 'MAPE (%)']

    for idx, (metric, name) in enumerate(zip(metrics_to_plot, metric_names)):
        ax = axes[idx // 2, idx % 2]

        model_names = [m['model_name'] for m in all_metrics]
        train_vals = [m['train'][metric] for m in all_metrics]
        test_vals = [m['test'][metric] for m in all_metrics]

        x = np.arange(len(model_names))
        width = 0.35

        ax.bar(x - width/2, train_vals, width, label='Train', alpha=0.8)
        ax.bar(x + width/2, test_vals, width, label='Test', alpha=0.8)

        ax.set_ylabel(name, fontsize=12)
        ax.set_title(f'{name} por Modelo', fontsize=13, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=15, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plots['metrics_comparison'] = fig

    # 2. Predicciones vs valores reales
    print("[2/5] Generando gráficos de predicciones...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f'Predicciones vs Valores Reales - {target_col}',
                 fontsize=16, fontweight='bold')

    for idx, metrics in enumerate(all_metrics):
        y_test_vals = np.array(metrics['predictions']['y_test'])
        y_pred_vals = np.array(metrics['predictions']['y_test_pred'])

        axes[idx].scatter(y_test_vals, y_pred_vals, alpha=0.5, s=10)
        axes[idx].plot([y_test_vals.min(), y_test_vals.max()],
                       [y_test_vals.min(), y_test_vals.max()],
                       'r--', linewidth=2, label='Predicción perfecta')

        axes[idx].set_xlabel('Valor Real', fontsize=11)
        axes[idx].set_ylabel('Predicción', fontsize=11)
        axes[idx].set_title(f"{metrics['model_name']}\n(R² = {metrics['test']['r2']:.3f})",
                           fontweight='bold')
        axes[idx].grid(alpha=0.3)
        axes[idx].legend()

    plt.tight_layout()
    plots['predictions'] = fig

    # 3. Análisis de residuos
    print("[3/5] Generando análisis de residuos...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f'Análisis de Residuos - {target_col}',
                 fontsize=16, fontweight='bold')

    for idx, metrics in enumerate(all_metrics):
        y_test_vals = np.array(metrics['predictions']['y_test'])
        y_pred_vals = np.array(metrics['predictions']['y_test_pred'])
        residuals = y_test_vals - y_pred_vals

        axes[idx].scatter(y_pred_vals, residuals, alpha=0.5, s=10)
        axes[idx].axhline(y=0, color='r', linestyle='--', linewidth=2)

        axes[idx].set_xlabel('Predicción', fontsize=11)
        axes[idx].set_ylabel('Residuos', fontsize=11)
        axes[idx].set_title(f"{metrics['model_name']}\nGráfico de Residuos",
                           fontweight='bold')
        axes[idx].grid(alpha=0.3)

    plt.tight_layout()
    plots['residuals'] = fig

    # 4. Diagnósticos detallados del mejor modelo
    print("[4/5] Generando diagnósticos detallados...")
    best_model_metrics = max(all_metrics, key=lambda x: x['test']['r2'])
    best_model_name = best_model_metrics['model_name']

    y_test_vals = np.array(best_model_metrics['predictions']['y_test'])
    y_pred_vals = np.array(best_model_metrics['predictions']['y_test_pred'])
    residuals = y_test_vals - y_pred_vals

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle(f'Diagnósticos Detallados: {best_model_name} - {target_col}',
                 fontsize=16, fontweight='bold')

    # 4.1 Residuos vs Predicciones
    ax = axes[0, 0]
    ax.scatter(y_pred_vals, residuals, alpha=0.5, s=10)
    ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
    ax.set_xlabel('Valores Predichos', fontsize=11)
    ax.set_ylabel('Residuos', fontsize=11)
    ax.set_title('Residuos vs Predicciones\n(Debe ser aleatorio)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Línea de tendencia
    z = np.polyfit(y_pred_vals, residuals, 2)
    p = np.poly1d(z)
    x_line = np.linspace(y_pred_vals.min(), y_pred_vals.max(), 100)
    ax.plot(x_line, p(x_line), "g-", linewidth=2, alpha=0.7, label='Tendencia cuadrática')
    ax.legend()

    # 4.2 Q-Q Plot
    ax = axes[0, 1]
    stats.probplot(residuals, dist="norm", plot=ax)
    ax.set_title('Q-Q Plot\n(Verifica normalidad de residuos)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # 4.3 Histograma de residuos
    ax = axes[1, 0]
    ax.hist(residuals, bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(x=0, color='r', linestyle='--', linewidth=2)
    ax.set_xlabel('Residuos', fontsize=11)
    ax.set_ylabel('Frecuencia', fontsize=11)
    ax.set_title('Distribución de Residuos\n(Debe ser normal, centrada en 0)',
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    mean_res = residuals.mean()
    std_res = residuals.std()
    ax.text(0.02, 0.98, f'Media: {mean_res:.4f}\nStd: {std_res:.4f}',
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # 4.4 Residuos vs Índice
    ax = axes[1, 1]
    ax.scatter(range(len(residuals)), residuals, alpha=0.5, s=10)
    ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
    ax.set_xlabel('Índice de Observación', fontsize=11)
    ax.set_ylabel('Residuos', fontsize=11)
    ax.set_title('Residuos vs Índice\n(Detecta patrones temporales)',
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plots['diagnostics'] = fig

    # 5. Feature importance (Random Forest)
    print("[5/5] Generando feature importance...")
    fig, ax = plt.subplots(figsize=(10, 8))

    importances = rf_model.feature_importances_
    feature_names = X_train.columns
    indices = np.argsort(importances)[::-1][:20]  # Top 20

    ax.barh(range(len(indices)), importances[indices], alpha=0.8)
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel('Importancia', fontsize=12)
    ax.set_title(f'Top 20 Features más Importantes - Random Forest\n(Target: {target_col})',
                 fontsize=14, fontweight='bold')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plots['feature_importance'] = fig

    print("\nVisualizaciones completadas.")

    return plots


def save_regression_models(
    knn_model: KNeighborsRegressor,
    ridge_model: Ridge,
    rf_model: RandomForestRegressor,
    all_metrics: List[Dict[str, Any]],
    X_train: pd.DataFrame,
    parameters: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Guarda todos los modelos entrenados, métricas y metadatos.

    Guarda:
    - Modelos entrenados
    - Nombres de features
    - Métricas completas
    - Resumen con mejor modelo

    Args:
        knn_model: Modelo KNN entrenado
        ridge_model: Modelo Ridge entrenado
        rf_model: Modelo Random Forest entrenado
        all_metrics: Lista con métricas de todos los modelos
        X_train: Features de entrenamiento (para nombres de columnas)
        parameters: Parámetros de configuración (incluye target_col)

    Returns:
        Diccionario con models, feature_names, metrics y summary
    """
    print("\n" + "=" * 80)
    print("PREPARANDO MODELOS Y MÉTRICAS PARA GUARDADO")
    print("=" * 80)

    target_col = parameters.get('target_col', 'systolic_bp')

    models = {
        'knn': knn_model,
        'ridge': ridge_model,
        'random_forest': rf_model
    }

    # Feature names
    feature_names = list(X_train.columns)

    # Limpiar métricas para JSON (remover predictions que son muy grandes)
    metrics_clean = []
    for m in all_metrics:
        m_copy = m.copy()
        del m_copy['predictions']
        metrics_clean.append(m_copy)

    # Encontrar mejor modelo
    best_model_metrics = max(all_metrics, key=lambda x: x['test']['r2'])

    # Crear resumen
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    summary = {
        'timestamp': timestamp,
        'target_variable': target_col,
        'models_trained': list(models.keys()),
        'num_features': len(feature_names),
        'best_model': best_model_metrics['model_name'],
        'best_r2': best_model_metrics['test']['r2'],
        'best_rmse': best_model_metrics['test']['rmse'],
        'best_mae': best_model_metrics['test']['mae'],
    }

    print(f"\nModelos preparados para guardado:")
    print(f"  - Target variable: {target_col}")
    print(f"  - Total modelos: {len(models)}")
    print(f"  - Total features: {len(feature_names)}")
    print(f"  - Mejor modelo: {summary['best_model']} (R²: {summary['best_r2']:.4f})")

    return {
        'models': models,
        'feature_names': feature_names,
        'metrics': metrics_clean,
        'summary': summary
    }
