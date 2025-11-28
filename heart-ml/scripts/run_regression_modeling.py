"""
Script completo para entrenamiento y evaluación de modelos de regresión.

Targets de regresión:
- Presión arterial sistólica (systolic_bp)
- Presión arterial diastólica (diastolic_bp)
- BMI (índice de masa corporal)

Modelos implementados:
1. K-Nearest Neighbors Regressor con GridSearchCV
2. Linear Regression con regularización (Ridge, Lasso)
3. Random Forest Regressor

Métricas calculadas:
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- R² (Coefficient of Determination)
- MAPE (Mean Absolute Percentage Error)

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

# Agregar el directorio src al path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from heart_ml.pipelines.data_preparation_cardio.nodes import (
    load_primary_with_target,
    engineer_features,
    impute_missing_values,
    prepare_regression_data,
)

# Modelos
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor

# Herramientas de evaluación
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    mean_absolute_percentage_error,
)
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler, RobustScaler
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


def detect_and_handle_outliers(X_train, y_train, X_test, method='iqr', threshold=3.0):
    """
    Detecta y maneja outliers en el target usando IQR o Z-score.

    Args:
        X_train: Features de entrenamiento
        y_train: Target de entrenamiento
        X_test: Features de test
        method: 'iqr' o 'zscore'
        threshold: Umbral para considerar outlier (IQR: 1.5-3.0, Z-score: 2.5-3.5)

    Returns:
        X_train, y_train, X_test limpios (sin outliers en train)
    """
    print(f"\n🔍 Detectando outliers usando método: {method.upper()}")
    print(f"   Tamaño original train: {len(y_train)}")

    if method == 'iqr':
        Q1 = y_train.quantile(0.25)
        Q3 = y_train.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR

        mask = (y_train >= lower_bound) & (y_train <= upper_bound)

        print(f"   IQR: {IQR:.2f}")
        print(f"   Límites: [{lower_bound:.2f}, {upper_bound:.2f}]")

    else:  # zscore
        z_scores = np.abs(stats.zscore(y_train))
        mask = z_scores < threshold

        print(f"   Threshold Z-score: {threshold}")

    outliers_count = (~mask).sum()
    outliers_pct = (outliers_count / len(y_train)) * 100

    print(f"   Outliers detectados: {outliers_count:,} ({outliers_pct:.2f}%)")

    # Filtrar outliers solo de training
    X_train_clean = X_train[mask]
    y_train_clean = y_train[mask]

    print(f"   Tamaño limpio train: {len(y_train_clean)}")
    print(f"   ✓ Outliers removidos del training set")

    return X_train_clean, y_train_clean, X_test


def prepare_data(target_col='systolic_bp', sample_fraction=0.1):
    """
    Carga y prepara los datos para modelado de regresión.

    Args:
        target_col: Columna objetivo para regresión
        sample_fraction: Fracción del dataset a usar (0.1 = 10%)

    Returns:
        Tupla con (X_train, X_test, y_train, y_test, target_col)
    """
    print("\n" + "=" * 80)
    print(f"ETAPA 1: PREPARACIÓN DE DATOS (Target: {target_col})")
    print("=" * 80)

    # Cargar dataset primario
    print("\n[1/6] Cargando dataset primario...")
    primary_path = Path("data/03_primary/primary_dataset.parquet")
    primary_df = pd.read_parquet(primary_path)
    print(f"Cargado: {primary_df.shape}")

    # Filtrar solo registros con target
    print("\n[2/6] Filtrando registros con target...")
    df_with_target = load_primary_with_target(primary_df)

    # Muestreo para acelerar entrenamiento
    print(f"\n[3/6] Tomando muestra del {sample_fraction*100:.0f}% del dataset...")
    from sklearn.model_selection import train_test_split
    df_sample, _ = train_test_split(
        df_with_target,
        train_size=sample_fraction,
        random_state=42
    )
    print(f"Dataset reducido: {len(df_with_target):,} → {len(df_sample):,} registros")

    # Feature engineering
    print("\n[4/6] Aplicando feature engineering...")
    df_features = engineer_features(df_sample)

    # Imputación
    print("\n[5/6] Imputando valores faltantes...")
    df_imputed = impute_missing_values(df_features)

    # Preparar datos para regresión
    print("\n[6/6] Preparando datos para regresión...")
    X_train, X_test, y_train, y_test = prepare_regression_data(
        df_imputed,
        target_col=target_col,
        test_size=0.2,
        random_state=42
    )

    # Detectar y manejar outliers (solo en train)
    print("\n[EXTRA] Manejo de outliers...")
    X_train, y_train, X_test = detect_and_handle_outliers(
        X_train, y_train, X_test,
        method='iqr',
        threshold=2.5  # Menos restrictivo que 1.5, más restrictivo que 3.0
    )

    return X_train, X_test, y_train, y_test, target_col


def train_knn_regressor(X_train, y_train):
    """Entrena KNN Regressor con GridSearchCV."""
    print("\n" + "=" * 80)
    print("ENTRENANDO: K-NEAREST NEIGHBORS REGRESSOR")
    print("=" * 80)

    # Usar RobustScaler (mejor para outliers)
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    print("✓ Usando RobustScaler (robusto a outliers)")

    # Grid de hiperparámetros (k más altos para reducir overfitting)
    param_grid = {
        'n_neighbors': [10, 15, 20, 30, 50],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }

    print("\nBúsqueda de hiperparámetros con GridSearchCV...")

    knn = KNeighborsRegressor()
    grid_search = GridSearchCV(
        knn,
        param_grid,
        cv=5,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train_scaled, y_train)

    print(f"\n✓ Mejores hiperparámetros: {grid_search.best_params_}")
    print(f"  MSE (CV): {-grid_search.best_score_:.2f}")

    best_model = grid_search.best_estimator_
    best_model.scaler = scaler

    return best_model


def train_ridge_regression(X_train, y_train):
    """Entrena Ridge Regression (L2 regularization)."""
    print("\n" + "=" * 80)
    print("ENTRENANDO: RIDGE REGRESSION (L2)")
    print("=" * 80)

    # Usar RobustScaler
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    print("✓ Usando RobustScaler (robusto a outliers)")

    # Grid de hiperparámetros
    param_grid = {
        'alpha': [0.001, 0.01, 0.1, 1, 10, 100, 1000]
    }

    print("\nBúsqueda de hiperparámetros con GridSearchCV...")

    ridge = Ridge(random_state=42)
    grid_search = GridSearchCV(
        ridge,
        param_grid,
        cv=5,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train_scaled, y_train)

    print(f"\n✓ Mejor alpha: {grid_search.best_params_['alpha']}")
    print(f"  MSE (CV): {-grid_search.best_score_:.2f}")

    best_model = grid_search.best_estimator_
    best_model.scaler = scaler

    return best_model


def train_random_forest_regressor(X_train, y_train):
    """Entrena Random Forest Regressor."""
    print("\n" + "=" * 80)
    print("ENTRENANDO: RANDOM FOREST REGRESSOR")
    print("=" * 80)

    # Grid de hiperparámetros (mejor regularización para reducir overfitting)
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [10, 15, 20],  # Limitamos profundidad máxima
        'min_samples_split': [10, 20, 30],  # Aumentamos para reducir overfitting
        'min_samples_leaf': [5, 10, 15],    # Aumentamos para regularizar
        'max_features': [0.5, 'sqrt']        # Reducimos features por split
    }

    print("\nBúsqueda de hiperparámetros con GridSearchCV...")

    rf = RandomForestRegressor(random_state=42, n_jobs=-1)
    grid_search = GridSearchCV(
        rf,
        param_grid,
        cv=3,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    print(f"\n✓ Mejores hiperparámetros: {grid_search.best_params_}")
    print(f"  MSE (CV): {-grid_search.best_score_:.2f}")

    return grid_search.best_estimator_


def evaluate_regression_model(model, X_train, X_test, y_train, y_test, model_name, target_col):
    """Evalúa un modelo de regresión con métricas completas."""
    print("\n" + "=" * 80)
    print(f"EVALUANDO: {model_name}")
    print("=" * 80)

    # Escalar si es necesario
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
        'target': target_col,
        'train': {
            'rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
            'mae': mean_absolute_error(y_train, y_train_pred),
            'r2': r2_score(y_train, y_train_pred),
            'mape': mean_absolute_percentage_error(y_train, y_train_pred) * 100
        },
        'test': {
            'rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
            'mae': mean_absolute_error(y_test, y_test_pred),
            'r2': r2_score(y_test, y_test_pred),
            'mape': mean_absolute_percentage_error(y_test, y_test_pred) * 100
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
        print(f"\n⚠ ADVERTENCIA: Posible overfitting (gap R² train-test: {r2_gap:.4f})")
    elif metrics['test']['r2'] < 0.3:
        print(f"\n⚠ ADVERTENCIA: Posible underfitting (R² test: {metrics['test']['r2']:.4f})")
    else:
        print(f"\n✓ Modelo con buen balance bias-variance")

    # Guardar predicciones para plots
    metrics['y_test'] = y_test.tolist()
    metrics['y_test_pred'] = y_test_pred.tolist()
    metrics['y_test_array'] = y_test  # Array para diagnósticos
    metrics['y_test_pred_array'] = y_test_pred

    return metrics


def plot_diagnostics(y_test, y_pred, model_name, output_dir, target_col):
    """
    Genera plots de diagnóstico detallados para regresión:
    - Residuos vs Predicciones
    - Q-Q Plot (normalidad de residuos)
    - Histograma de residuos
    - Residuos vs Index (detectar patrones temporales)
    """
    residuals = y_test - y_pred

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle(f'Diagnósticos de Regresión: {model_name} - {target_col}',
                 fontsize=16, fontweight='bold')

    # 1. Residuos vs Predicciones (debe ser aleatorio sin patrón)
    ax = axes[0, 0]
    ax.scatter(y_pred, residuals, alpha=0.5, s=10)
    ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
    ax.set_xlabel('Valores Predichos', fontsize=11)
    ax.set_ylabel('Residuos', fontsize=11)
    ax.set_title('Residuos vs Predicciones\n(Debe ser aleatorio)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Añadir líneas de tendencia
    z = np.polyfit(y_pred, residuals, 2)
    p = np.poly1d(z)
    x_line = np.linspace(y_pred.min(), y_pred.max(), 100)
    ax.plot(x_line, p(x_line), "g-", linewidth=2, alpha=0.7, label='Tendencia cuadrática')
    ax.legend()

    # 2. Q-Q Plot (normalidad de residuos)
    ax = axes[0, 1]
    stats.probplot(residuals, dist="norm", plot=ax)
    ax.set_title('Q-Q Plot\n(Verifica normalidad de residuos)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # 3. Histograma de residuos
    ax = axes[1, 0]
    ax.hist(residuals, bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(x=0, color='r', linestyle='--', linewidth=2)
    ax.set_xlabel('Residuos', fontsize=11)
    ax.set_ylabel('Frecuencia', fontsize=11)
    ax.set_title('Distribución de Residuos\n(Debe ser normal, centrada en 0)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Añadir estadísticas
    mean_res = residuals.mean()
    std_res = residuals.std()
    ax.text(0.02, 0.98, f'Media: {mean_res:.4f}\nStd: {std_res:.4f}',
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # 4. Residuos vs Index (detectar autocorrelación o patrones)
    ax = axes[1, 1]
    ax.scatter(range(len(residuals)), residuals, alpha=0.5, s=10)
    ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
    ax.set_xlabel('Índice de Observación', fontsize=11)
    ax.set_ylabel('Residuos', fontsize=11)
    ax.set_title('Residuos vs Índice\n(Detecta patrones temporales)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / f'diagnostics_{model_name.lower().replace(" ", "_")}_{target_col}.png',
                dpi=300, bbox_inches='tight')
    plt.close()


def plot_regression_results(all_metrics, output_dir, target_col):
    """Genera visualizaciones de resultados de regresión."""
    print("\n" + "=" * 80)
    print("GENERANDO VISUALIZACIONES")
    print("=" * 80)

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Comparación de métricas
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'Comparación de Modelos de Regresión - Target: {target_col}',
                 fontsize=16, fontweight='bold')

    metrics_to_plot = ['rmse', 'mae', 'r2', 'mape']
    metric_names = ['RMSE', 'MAE', 'R²', 'MAPE (%)']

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

    plt.tight_layout()
    plt.savefig(output_dir / f'regression_metrics_{target_col}.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Guardado: regression_metrics_{target_col}.png")
    plt.close()

    # 2. Predicted vs Actual
    fig, axes = plt.subplots(1, len(all_metrics), figsize=(15, 4))
    if len(all_metrics) == 1:
        axes = [axes]

    for idx, metrics in enumerate(all_metrics):
        y_test = np.array(metrics['y_test'])
        y_pred = np.array(metrics['y_test_pred'])

        axes[idx].scatter(y_test, y_pred, alpha=0.5, s=10)
        axes[idx].plot([y_test.min(), y_test.max()],
                       [y_test.min(), y_test.max()],
                       'r--', linewidth=2)

        axes[idx].set_xlabel('Valor Real', fontsize=11)
        axes[idx].set_ylabel('Predicción', fontsize=11)
        axes[idx].set_title(f"{metrics['model_name']}\n(R² = {metrics['test']['r2']:.3f})",
                           fontweight='bold')
        axes[idx].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / f'predicted_vs_actual_{target_col}.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Guardado: predicted_vs_actual_{target_col}.png")
    plt.close()

    # 3. Residuals
    fig, axes = plt.subplots(1, len(all_metrics), figsize=(15, 4))
    if len(all_metrics) == 1:
        axes = [axes]

    for idx, metrics in enumerate(all_metrics):
        y_test = np.array(metrics['y_test'])
        y_pred = np.array(metrics['y_test_pred'])
        residuals = y_test - y_pred

        axes[idx].scatter(y_pred, residuals, alpha=0.5, s=10)
        axes[idx].axhline(y=0, color='r', linestyle='--', linewidth=2)

        axes[idx].set_xlabel('Predicción', fontsize=11)
        axes[idx].set_ylabel('Residuos', fontsize=11)
        axes[idx].set_title(f"{metrics['model_name']}\nGráfico de Residuos", fontweight='bold')
        axes[idx].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / f'residuals_{target_col}.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Guardado: residuals_{target_col}.png")
    plt.close()


def save_results(models, all_metrics, X_train, target_col):
    """Guarda modelos y resultados."""
    print("\n" + "=" * 80)
    print("GUARDANDO MODELOS Y RESULTADOS")
    print("=" * 80)

    # Crear directorios
    models_dir = Path(f"data/06_models/regression/{target_col}")
    reporting_dir = Path(f"data/08_reporting/regression")
    models_dir.mkdir(parents=True, exist_ok=True)
    reporting_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Guardar modelos
    for model_name, model in models.items():
        model_path = models_dir / f"{model_name.lower().replace(' ', '_')}.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        print(f"  ✓ Modelo guardado: {model_path}")

    # Guardar feature names
    feature_names_path = models_dir / "feature_names.pkl"
    with open(feature_names_path, 'wb') as f:
        pickle.dump(list(X_train.columns), f)

    # Guardar métricas
    metrics_path = reporting_dir / f"metrics_{target_col}_{timestamp}.json"
    with open(metrics_path, 'w') as f:
        metrics_clean = []
        for m in all_metrics:
            m_copy = m.copy()
            # Eliminar arrays de numpy que no son serializables
            if 'y_test' in m_copy:
                del m_copy['y_test']
            if 'y_test_pred' in m_copy:
                del m_copy['y_test_pred']
            if 'y_test_array' in m_copy:
                del m_copy['y_test_array']
            if 'y_test_pred_array' in m_copy:
                del m_copy['y_test_pred_array']
            metrics_clean.append(m_copy)
        json.dump(metrics_clean, f, indent=2)
    print(f"  ✓ Métricas guardadas: {metrics_path}")


def run_for_target(target_col):
    """Ejecuta el pipeline completo para un target específico."""
    print("\n" + "=" * 80 * 2)
    print(f"MODELADO DE REGRESIÓN - TARGET: {target_col.upper()}")
    print("=" * 80 * 2)

    # 1. Preparar datos
    X_train, X_test, y_train, y_test, target_col = prepare_data(target_col)

    # 2. Entrenar modelos
    print("\n" + "=" * 80)
    print("ETAPA 2: ENTRENAMIENTO DE MODELOS")
    print("=" * 80)

    models = {}

    print("\n--- Modelo 1/3: KNN Regressor ---")
    models['KNN'] = train_knn_regressor(X_train, y_train)

    print("\n--- Modelo 2/3: Ridge Regression ---")
    models['Ridge'] = train_ridge_regression(X_train, y_train)

    print("\n--- Modelo 3/3: Random Forest ---")
    models['Random Forest'] = train_random_forest_regressor(X_train, y_train)

    # 3. Evaluar
    print("\n" + "=" * 80)
    print("ETAPA 3: EVALUACIÓN DE MODELOS")
    print("=" * 80)

    all_metrics = []
    for name, model in models.items():
        metrics = evaluate_regression_model(
            model, X_train, X_test, y_train, y_test, name, target_col
        )
        all_metrics.append(metrics)

    # 4. Visualizaciones
    reporting_dir = Path(f"data/08_reporting/regression")
    plot_regression_results(all_metrics, reporting_dir, target_col)

    # 4.5. Plots de diagnóstico detallados para cada modelo
    print("\n" + "=" * 80)
    print("ETAPA 4.5: DIAGNÓSTICOS DETALLADOS")
    print("=" * 80)

    for metrics in all_metrics:
        y_test_arr = metrics['y_test_array']
        y_pred_arr = metrics['y_test_pred_array']
        model_name = metrics['model_name']

        print(f"\n  Generando diagnósticos para {model_name}...")
        plot_diagnostics(y_test_arr, y_pred_arr, model_name, reporting_dir, target_col)
        print(f"  ✓ Diagnósticos guardados para {model_name}")

    # 5. Guardar
    save_results(models, all_metrics, X_train, target_col)

    # Resumen
    best_model = max(all_metrics, key=lambda x: x['test']['r2'])
    print(f"\n🏆 MEJOR MODELO para {target_col}: {best_model['model_name']}")
    print(f"   R² (test): {best_model['test']['r2']:.4f}")
    print(f"   RMSE (test): {best_model['test']['rmse']:.4f}")

    return all_metrics


def run():
    """Función principal."""
    print("\n" + "=" * 80)
    print("MODELADO DE REGRESIÓN - MÚLTIPLES TARGETS")
    print("=" * 80)

    # Targets a modelar
    targets = ['systolic_bp', 'diastolic_bp', 'bmi']

    all_results = {}

    for target in targets:
        results = run_for_target(target)
        all_results[target] = results

    # Resumen final
    print("\n" + "=" * 80)
    print("✓ MODELADO DE REGRESIÓN COMPLETADO")
    print("=" * 80)

    print("\n📊 Mejores modelos por target:")
    for target, results in all_results.items():
        best = max(results, key=lambda x: x['test']['r2'])
        print(f"\n{target}:")
        print(f"  Modelo: {best['model_name']}")
        print(f"  R²: {best['test']['r2']:.4f}")
        print(f"  RMSE: {best['test']['rmse']:.4f}")


if __name__ == "__main__":
    run()
