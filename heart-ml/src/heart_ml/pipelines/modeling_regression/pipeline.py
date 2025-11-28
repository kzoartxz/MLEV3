"""
Pipeline de modelado supervisado de regresión.

Este pipeline implementa un flujo completo de regresión para predicción de variables
continuas relacionadas con la salud cardiovascular:
- Presión arterial sistólica (systolic_bp)
- Presión arterial diastólica (diastolic_bp)
- Índice de masa corporal (BMI)

El pipeline incluye:
1. Preparación de datos (sampling, feature engineering, imputación)
2. División en train/test
3. Detección y manejo de outliers
4. Entrenamiento de 3 modelos: KNN, Ridge, Random Forest
5. Evaluación completa con múltiples métricas (RMSE, MAE, R², MAPE)
6. Visualización de resultados (scatter, residuos, diagnósticos)
7. Guardado de modelos y métricas

El pipeline está diseñado para prevenir data leakage y facilitar el
seguimiento de experimentos con Kedro.
"""

from kedro.pipeline import Pipeline, node, pipeline
from .nodes import (
    sample_dataset,
    prepare_regression_data,
    detect_and_handle_outliers,
    train_knn_regressor,
    train_ridge_regression,
    train_random_forest_regressor,
    evaluate_all_regression_models,
    plot_regression_results,
    save_regression_models,
)
from heart_ml.pipelines.data_preparation_cardio.nodes import (
    load_primary_with_target,
    engineer_features,
    impute_missing_values,
)


def create_pipeline(**kwargs) -> Pipeline:
    """
    Crea el pipeline de modelado supervisado de regresión.

    El pipeline sigue este flujo:
    1. Datos preparados → Preparación de regresión (separar X, y y split)
    2. Train/Test split → Detección y manejo de outliers
    3. Datos limpios → Entrenamiento paralelo de 3 modelos
    4. Modelos entrenados → Evaluación con métricas completas
    5. Evaluación → Visualización de resultados
    6. Todo → Guardado de modelos y métricas

    Args:
        **kwargs: Argumentos adicionales de Kedro

    Returns:
        Pipeline de Kedro con todos los nodos conectados
    """
    return pipeline(
        [
            # ETAPA 0: Preparación inicial de datos
            # =====================================
            # Carga dataset primario, filtra registros con target y prepara features

            node(
                func=load_primary_with_target,
                inputs="primary_dataset",
                outputs="regression_primary_with_target",
                name="load_primary_data",
                tags=["regression", "data_prep"]
            ),

            node(
                func=sample_dataset,
                inputs=[
                    "regression_primary_with_target",
                    "params:regression"
                ],
                outputs="regression_primary_sampled",
                name="sample_dataset",
                tags=["regression", "data_prep"]
            ),

            node(
                func=engineer_features,
                inputs="regression_primary_sampled",
                outputs="regression_features_engineered",
                name="engineer_features",
                tags=["regression", "data_prep"]
            ),

            node(
                func=impute_missing_values,
                inputs="regression_features_engineered",
                outputs="regression_features_imputed",
                name="impute_missing",
                tags=["regression", "data_prep"]
            ),

            # ETAPA 1: Preparación de datos para regresión
            # ============================================
            # Separa features y target, y divide en train/test

            node(
                func=prepare_regression_data,
                inputs=[
                    "regression_features_imputed",
                    "params:regression"
                ],
                outputs=[
                    "regression_X_train_raw",
                    "regression_X_test_raw",
                    "regression_y_train_raw",
                    "regression_y_test_raw"
                ],
                name="prepare_regression_data",
                tags=["regression", "data_prep"]
            ),

            # ETAPA 2: Detección y manejo de outliers
            # ========================================
            # Detecta y remueve outliers solo del conjunto de entrenamiento

            node(
                func=detect_and_handle_outliers,
                inputs=[
                    "regression_X_train_raw",
                    "regression_X_test_raw",
                    "regression_y_train_raw",
                    "regression_y_test_raw",
                    "params:regression"
                ],
                outputs=[
                    "regression_X_train",
                    "regression_X_test",
                    "regression_y_train",
                    "regression_y_test"
                ],
                name="handle_outliers",
                tags=["regression", "preprocessing", "outliers"]
            ),

            # ETAPA 3: Entrenamiento de modelos (PARALELO)
            # =============================================
            # Estos 3 nodos se ejecutan en paralelo ya que son independientes

            # Modelo 1: K-Nearest Neighbors Regressor
            node(
                func=train_knn_regressor,
                inputs=[
                    "regression_X_train",
                    "regression_y_train",
                    "params:regression"
                ],
                outputs="knn_regression_model",
                name="train_knn_regressor",
                tags=["regression", "training", "knn"]
            ),

            # Modelo 2: Ridge Regression (L2)
            node(
                func=train_ridge_regression,
                inputs=[
                    "regression_X_train",
                    "regression_y_train",
                    "params:regression"
                ],
                outputs="ridge_regression_model",
                name="train_ridge_regressor",
                tags=["regression", "training", "ridge"]
            ),

            # Modelo 3: Random Forest Regressor
            node(
                func=train_random_forest_regressor,
                inputs=[
                    "regression_X_train",
                    "regression_y_train",
                    "params:regression"
                ],
                outputs="rf_regression_model",
                name="train_rf_regressor",
                tags=["regression", "training", "random_forest"]
            ),

            # ETAPA 4: Evaluación de modelos
            # ===============================
            # Evalúa todos los modelos con métricas completas (RMSE, MAE, R², MAPE)

            node(
                func=evaluate_all_regression_models,
                inputs=[
                    "knn_regression_model",
                    "ridge_regression_model",
                    "rf_regression_model",
                    "regression_X_train",
                    "regression_X_test",
                    "regression_y_train",
                    "regression_y_test"
                ],
                outputs="regression_metrics",
                name="evaluate_regression_models",
                tags=["regression", "evaluation"]
            ),

            # ETAPA 5: Visualización de resultados
            # ====================================
            # Genera scatter plots, análisis de residuos, y feature importance

            node(
                func=plot_regression_results,
                inputs=[
                    "regression_metrics",
                    "regression_X_train",
                    "rf_regression_model",
                    "params:regression"
                ],
                outputs="regression_plots",
                name="plot_regression_results",
                tags=["regression", "visualization"]
            ),

            # ETAPA 6: Guardado de modelos y métricas
            # ========================================
            # Prepara todos los artefactos para guardado

            node(
                func=save_regression_models,
                inputs=[
                    "knn_regression_model",
                    "ridge_regression_model",
                    "rf_regression_model",
                    "regression_metrics",
                    "regression_X_train",
                    "params:regression"
                ],
                outputs="regression_model_artifacts",
                name="save_regression_models",
                tags=["regression", "persistence"]
            ),
        ],
        namespace="modeling_regression",
        tags="regression_pipeline"
    )
