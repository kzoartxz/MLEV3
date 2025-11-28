"""
Pipeline de modelado supervisado de clasificación.

Este pipeline implementa un flujo completo de clasificación para predicción de
enfermedad cardiovascular, incluyendo:

1. Preparación de datos con SMOTE para balancear clases
2. Entrenamiento de 3 modelos: KNN, Logistic Regression, Random Forest
3. Optimización de thresholds para maximizar F1-Score
4. Evaluación completa con múltiples métricas
5. Visualización de resultados
6. Guardado de modelos y métricas

El pipeline está diseñado para prevenir data leakage y facilitar el
seguimiento de experimentos con Kedro.
"""

from kedro.pipeline import Pipeline, node, pipeline
from .nodes import (
    sample_dataset,
    prepare_classification_data_with_smote,
    train_knn_classifier,
    train_logistic_regression,
    train_random_forest,
    evaluate_all_models,
    plot_classification_results,
    save_classification_models,
)
from heart_ml.pipelines.data_preparation_cardio.nodes import (
    load_primary_with_target,
    engineer_features,
    impute_missing_values,
    prepare_classification_data,
)


def create_pipeline(**kwargs) -> Pipeline:
    """
    Crea el pipeline de modelado supervisado de clasificación.

    El pipeline sigue este flujo:
    1. Datos preparados (X_train, X_test, y_train, y_test) → SMOTE balancing
    2. SMOTE balancing → Entrenamiento paralelo de 3 modelos
    3. Modelos entrenados → Evaluación con threshold optimization
    4. Evaluación → Visualización de resultados
    5. Todo → Guardado de modelos y métricas

    Args:
        **kwargs: Argumentos adicionales de Kedro

    Returns:
        Pipeline de Kedro con todos los nodos conectados
    """
    return pipeline(
        [
            # ETAPA 0: Preparación inicial de datos
            # =====================================
            # Carga dataset primario y prepara para clasificación

            node(
                func=load_primary_with_target,
                inputs="primary_dataset",
                outputs="primary_with_target",
                name="load_primary_data",
                tags=["classification", "data_prep"]
            ),

            node(
                func=sample_dataset,
                inputs=[
                    "primary_with_target",
                    "params:classification"
                ],
                outputs="primary_sampled",
                name="sample_dataset",
                tags=["classification", "data_prep"]
            ),

            node(
                func=engineer_features,
                inputs="primary_sampled",
                outputs="features_engineered",
                name="engineer_features",
                tags=["classification", "data_prep"]
            ),

            node(
                func=impute_missing_values,
                inputs="features_engineered",
                outputs="features_imputed",
                name="impute_missing",
                tags=["classification", "data_prep"]
            ),

            node(
                func=prepare_classification_data,
                inputs=[
                    "features_imputed",
                    "params:classification.test_size",
                    "params:classification.random_state"
                ],
                outputs=[
                    "classification_X_train",
                    "classification_X_test",
                    "classification_y_train",
                    "classification_y_test"
                ],
                name="prepare_classification_split",
                tags=["classification", "data_prep"]
            ),

            # ETAPA 1: Preparación de datos con SMOTE
            # ========================================
            node(
                func=prepare_classification_data_with_smote,
                inputs=[
                    "classification_X_train",      # De data_preparation_cardio
                    "classification_X_test",       # De data_preparation_cardio
                    "classification_y_train",      # De data_preparation_cardio
                    "classification_y_test",       # De data_preparation_cardio
                    "params:classification"        # Parámetros de configuración
                ],
                outputs=[
                    "classification_X_train_balanced",
                    "classification_X_test_passthrough",
                    "classification_y_train_balanced",
                    "classification_y_test_passthrough"
                ],
                name="prepare_data_with_smote",
                tags=["classification", "data_prep", "preprocessing", "smote"]
            ),

            # ETAPA 2: Entrenamiento de modelos (PARALELO)
            # =============================================
            # Estos 3 nodos se ejecutan en paralelo ya que son independientes

            # Modelo 1: K-Nearest Neighbors
            node(
                func=train_knn_classifier,
                inputs=[
                    "classification_X_train_balanced",
                    "classification_y_train_balanced",
                    "params:classification"
                ],
                outputs="knn_model",
                name="train_knn_model",
                tags=["classification", "training", "knn"]
            ),

            # Modelo 2: Logistic Regression
            node(
                func=train_logistic_regression,
                inputs=[
                    "classification_X_train_balanced",
                    "classification_y_train_balanced",
                    "params:classification"
                ],
                outputs="logreg_model",
                name="train_logreg_model",
                tags=["classification", "training", "logistic_regression"]
            ),

            # Modelo 3: Random Forest
            node(
                func=train_random_forest,
                inputs=[
                    "classification_X_train_balanced",
                    "classification_y_train_balanced",
                    "params:classification"
                ],
                outputs="rf_model",
                name="train_rf_model",
                tags=["classification", "training", "random_forest"]
            ),

            # ETAPA 3: Evaluación de modelos
            # ===============================
            # Evalúa todos los modelos con threshold optimization
            node(
                func=evaluate_all_models,
                inputs=[
                    "knn_model",
                    "logreg_model",
                    "rf_model",
                    "classification_X_train_balanced",
                    "classification_X_test_passthrough",
                    "classification_y_train_balanced",
                    "classification_y_test_passthrough"
                ],
                outputs="classification_metrics",
                name="evaluate_models",
                tags=["classification", "evaluation"]
            ),

            # ETAPA 4: Visualización de resultados
            # ====================================
            # Genera curvas ROC, matrices de confusión, y feature importance
            node(
                func=plot_classification_results,
                inputs=[
                    "classification_metrics",
                    "classification_y_test_passthrough",
                    "classification_X_train_balanced",
                    "rf_model"
                ],
                outputs="classification_plots",
                name="plot_results",
                tags=["classification", "visualization"]
            ),

            # ETAPA 5: Guardado de modelos y métricas
            # ========================================
            # Prepara todos los artefactos para guardado
            node(
                func=save_classification_models,
                inputs=[
                    "knn_model",
                    "logreg_model",
                    "rf_model",
                    "classification_metrics",
                    "classification_X_train_balanced"
                ],
                outputs="classification_model_artifacts",
                name="save_models",
                tags=["classification", "persistence"]
            ),
        ],
        namespace="modeling_supervised",
        tags="classification_pipeline"
    )
