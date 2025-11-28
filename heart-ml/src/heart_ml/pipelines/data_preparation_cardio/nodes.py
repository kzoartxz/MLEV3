"""
Pipeline de preparación de datos y feature engineering.

Este módulo contiene nodos para:
- Carga y filtrado del dataset primario
- Ingeniería de features (ratios, binning, interacciones)
- Preparación de datos para modelado supervisado y no supervisado
- Imputación inteligente de valores faltantes
- Feature selection y transformaciones

Todos los nodos incluyen documentación en español y previenen data leakage.
"""
import pandas as pd
import numpy as np
from typing import Dict, Tuple, List
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split


def load_primary_with_target(primary_df: pd.DataFrame) -> pd.DataFrame:
    """
    Carga el dataset primario y filtra solo registros con target disponible.

    Este nodo es específico para modelado supervisado. Los registros sin target
    (principalmente del dataset smoking_drinking) se descartan.

    Args:
        primary_df: DataFrame del dataset primario completo

    Returns:
        DataFrame filtrado con solo registros que tienen target
    """
    print(f"Dataset primario original: {primary_df.shape}")

    # Filtrar solo registros con target disponible
    df_with_target = primary_df.dropna(subset=['has_heart_disease']).copy()

    print(f"Registros con target: {df_with_target.shape}")
    print(f"Registros descartados: {len(primary_df) - len(df_with_target)}")

    # Distribución del target
    target_dist = df_with_target['has_heart_disease'].value_counts()
    print(f"\nDistribución del target:")
    print(f"  - Sin enfermedad (0): {target_dist.get(0, 0):,}")
    print(f"  - Con enfermedad (1): {target_dist.get(1, 0):,}")

    return df_with_target


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crea features ingenierizados a partir de las variables existentes.

    Features creados:
    1. Ratios y combinaciones de presión arterial
    2. Categorización de BMI
    3. Categorización de edad
    4. Ratios de lípidos (colesterol)
    5. Indicadores de riesgo combinados
    6. Interacciones entre variables clave

    Args:
        df: DataFrame con variables base

    Returns:
        DataFrame con features adicionales ingenierizados
    """
    df_features = df.copy()

    print("Ingeniería de features...")

    # ===== PRESIÓN ARTERIAL =====
    # Ratio sistólica/diastólica
    df_features['bp_ratio'] = df_features['systolic_bp'] / (df_features['diastolic_bp'] + 1e-6)

    # Presión arterial media (MAP)
    df_features['mean_arterial_pressure'] = (
        df_features['systolic_bp'] + 2 * df_features['diastolic_bp']
    ) / 3

    # Presión de pulso
    df_features['pulse_pressure'] = (
        df_features['systolic_bp'] - df_features['diastolic_bp']
    )

    # Categoría de hipertensión (basado en guías AHA)
    df_features['hypertension_category'] = 'normal'
    df_features.loc[
        (df_features['systolic_bp'] >= 120) | (df_features['diastolic_bp'] >= 80),
        'hypertension_category'
    ] = 'elevated'
    df_features.loc[
        (df_features['systolic_bp'] >= 130) | (df_features['diastolic_bp'] >= 80),
        'hypertension_category'
    ] = 'stage1'
    df_features.loc[
        (df_features['systolic_bp'] >= 140) | (df_features['diastolic_bp'] >= 90),
        'hypertension_category'
    ] = 'stage2'
    df_features.loc[
        (df_features['systolic_bp'] >= 180) | (df_features['diastolic_bp'] >= 120),
        'hypertension_category'
    ] = 'crisis'

    # ===== BMI Y ANTROPOMETRÍA =====
    # Categorización de BMI (OMS)
    df_features['bmi_category'] = 'normal'
    df_features.loc[df_features['bmi'] < 18.5, 'bmi_category'] = 'underweight'
    df_features.loc[df_features['bmi'] >= 25, 'bmi_category'] = 'overweight'
    df_features.loc[df_features['bmi'] >= 30, 'bmi_category'] = 'obese'
    df_features.loc[df_features['bmi'] >= 35, 'bmi_category'] = 'obese_severe'

    # Ratio cintura/altura (si disponible)
    df_features['waist_height_ratio'] = (
        df_features['waistline_cm'] / df_features['height_cm']
    )

    # ===== EDAD =====
    # Categorización de edad
    df_features['age_group'] = 'adult'
    df_features.loc[df_features['age_years'] < 30, 'age_group'] = 'young'
    df_features.loc[df_features['age_years'] >= 50, 'age_group'] = 'middle_aged'
    df_features.loc[df_features['age_years'] >= 65, 'age_group'] = 'senior'

    # ===== LÍPIDOS =====
    # Ratio LDL/HDL (indicador de riesgo cardiovascular)
    df_features['ldl_hdl_ratio'] = (
        df_features['ldl_cholesterol'] / (df_features['hdl_cholesterol'] + 1e-6)
    )

    # Ratio colesterol total/HDL
    df_features['total_hdl_ratio'] = (
        df_features['total_cholesterol'] / (df_features['hdl_cholesterol'] + 1e-6)
    )

    # Colesterol no-HDL
    df_features['non_hdl_cholesterol'] = (
        df_features['total_cholesterol'] - df_features['hdl_cholesterol']
    )

    # Ratio triglicéridos/HDL (indicador de resistencia insulina)
    df_features['tg_hdl_ratio'] = (
        df_features['triglycerides'] / (df_features['hdl_cholesterol'] + 1e-6)
    )

    # ===== HÁBITOS Y LIFESTYLE =====
    # Score de riesgo por hábitos (suma de factores de riesgo)
    df_features['lifestyle_risk_score'] = (
        df_features['is_smoker'].fillna(0) +
        df_features['drinks_alcohol'].fillna(0) +
        (1 - df_features['is_active'].fillna(0.5))  # Invertir is_active (no activo = riesgo)
    )

    # ===== SÍNDROME METABÓLICO =====
    # Indicadores de síndrome metabólico
    df_features['has_metabolic_syndrome_indicators'] = 0

    # Obesidad abdominal (cintura alta)
    if 'waistline_cm' in df_features.columns:
        df_features.loc[
            ((df_features['sex'] == 'male') & (df_features['waistline_cm'] >= 102)) |
            ((df_features['sex'] == 'female') & (df_features['waistline_cm'] >= 88)),
            'has_metabolic_syndrome_indicators'
        ] += 1

    # Triglicéridos altos
    df_features.loc[df_features['triglycerides'] >= 150, 'has_metabolic_syndrome_indicators'] += 1

    # HDL bajo
    df_features.loc[
        ((df_features['sex'] == 'male') & (df_features['hdl_cholesterol'] < 40)) |
        ((df_features['sex'] == 'female') & (df_features['hdl_cholesterol'] < 50)),
        'has_metabolic_syndrome_indicators'
    ] += 1

    # Presión arterial alta
    df_features.loc[
        (df_features['systolic_bp'] >= 130) | (df_features['diastolic_bp'] >= 85),
        'has_metabolic_syndrome_indicators'
    ] += 1

    # Glucosa elevada
    df_features.loc[df_features['blood_sugar'] >= 100, 'has_metabolic_syndrome_indicators'] += 1

    # ===== INTERACCIONES =====
    # Edad x Presión sistólica (riesgo aumenta con edad)
    df_features['age_systolic_interaction'] = (
        df_features['age_years'] * df_features['systolic_bp'] / 100
    )

    # BMI x Edad
    df_features['bmi_age_interaction'] = (
        df_features['bmi'] * df_features['age_years'] / 100
    )

    # NUEVAS INTERACCIONES SIN DATA LEAKAGE:
    # Edad x Colesterol (riesgo cardiovascular aumenta con edad y colesterol)
    df_features['age_cholesterol_interaction'] = (
        df_features['age_years'] * df_features['total_cholesterol'] / 100
    )

    # Edad x Glucosa (riesgo de diabetes aumenta con edad)
    df_features['age_glucose_interaction'] = (
        df_features['age_years'] * df_features['blood_sugar'] / 10
    )

    # Peso x Altura (alternativa a BMI, útil para modelos)
    df_features['weight_height_ratio'] = (
        df_features['weight_kg'] / (df_features['height_cm'] / 100)
    )

    # Colesterol x Glucosa (síndrome metabólico)
    df_features['cholesterol_glucose_interaction'] = (
        df_features['total_cholesterol'] * df_features['blood_sugar'] / 100
    )

    # ===== INDICADORES BINARIOS =====
    # Hipertensión (binario)
    df_features['has_hypertension'] = (
        (df_features['systolic_bp'] >= 140) | (df_features['diastolic_bp'] >= 90)
    ).astype(int)

    # Obesidad (binario)
    df_features['is_obese'] = (df_features['bmi'] >= 30).astype(int)

    # Colesterol alto (binario)
    df_features['has_high_cholesterol'] = (
        df_features['total_cholesterol'] >= 240
    ).astype(int)

    # Glucosa alta (binario - pre-diabetes o diabetes)
    df_features['has_high_blood_sugar'] = (df_features['blood_sugar'] >= 100).astype(int)

    print(f"Features ingenierizados creados. Nuevas columnas: {len(df_features.columns) - len(df.columns)}")
    print(f"Total de columnas: {len(df_features.columns)}")

    return df_features


def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Imputa valores faltantes usando estrategias inteligentes.

    Estrategias:
    - Numéricas: mediana (más robusta a outliers)
    - Categóricas: moda
    - Booleanas: valor más conservador (0 = no riesgo)

    IMPORTANTE: Marca valores imputados para variables críticas (presión arterial)
    para permitir filtrado posterior de datos reales solamente.

    Args:
        df: DataFrame con valores faltantes

    Returns:
        DataFrame con valores imputados y flags de imputación
    """
    df_imputed = df.copy()

    print("\nImputación de valores faltantes...")

    # Crear flags de imputación para variables críticas de presión arterial
    critical_bp_cols = ['systolic_bp', 'diastolic_bp']
    for col in critical_bp_cols:
        if col in df_imputed.columns:
            flag_col = f'{col}_was_imputed'
            df_imputed[flag_col] = df_imputed[col].isna().astype(int)

    # Variables numéricas: imputar con mediana
    numeric_cols = df_imputed.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df_imputed[col].isna().sum() > 0 and not col.endswith('_was_imputed'):
            median_val = df_imputed[col].median()
            missing_count = df_imputed[col].isna().sum()
            df_imputed[col] = df_imputed[col].fillna(median_val)
            print(f"  {col}: {missing_count:,} valores imputados con mediana ({median_val:.1f})")

    # Variables categóricas: imputar con moda
    categorical_cols = df_imputed.select_dtypes(include=['object', 'category']).columns
    for col in categorical_cols:
        if df_imputed[col].isna().sum() > 0:
            mode_val = df_imputed[col].mode()[0] if len(df_imputed[col].mode()) > 0 else 'unknown'
            missing_count = df_imputed[col].isna().sum()
            df_imputed[col] = df_imputed[col].fillna(mode_val)
            print(f"  {col}: {missing_count:,} valores imputados con moda ({mode_val})")

    print(f"\nValores faltantes restantes: {df_imputed.isna().sum().sum()}")

    return df_imputed


def prepare_classification_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Prepara datos para modelado de clasificación.

    Realiza:
    - Selección de features relevantes
    - Separación de features y target
    - Split estratificado train/test
    - One-hot encoding de variables categóricas
    - Prevención de data leakage eliminando variables que podrían ser targets

    Args:
        df: DataFrame con features y target
        test_size: Proporción del conjunto de test
        random_state: Semilla para reproducibilidad

    Returns:
        Tupla con (X_train, X_test, y_train, y_test)
    """
    print("\n" + "=" * 80)
    print("PREPARACIÓN PARA CLASIFICACIÓN")
    print("=" * 80)

    # Separar features y target
    target_col = 'has_heart_disease'

    # Excluir target y variables que podrían causar data leakage
    # IMPORTANTE: No usar variables de presión arterial ni BMI como features
    # ya que podrían ser targets en otros pipelines
    exclude_cols = [
        target_col, 'dataset_source',
        # Variables de presión arterial (targets de regresión)
        'systolic_bp', 'diastolic_bp',
        # Variables derivadas de presión arterial
        'bp_ratio', 'mean_arterial_pressure', 'pulse_pressure',
        'has_hypertension', 'hypertension_category',
        'age_systolic_interaction',  # Interacción con systolic_bp
        # Variables de BMI (target de regresión)
        'bmi', 'bmi_category', 'is_obese',
        'bmi_age_interaction',  # Interacción con BMI
        'waist_height_ratio'  # Derivada de medidas corporales
    ]

    feature_cols = [col for col in df.columns if col not in exclude_cols]

    X = df[feature_cols].copy()
    y = df[target_col].copy()

    print(f"\nShape inicial: X={X.shape}, y={y.shape}")
    print(f"Target distribution: {y.value_counts().to_dict()}")

    # One-hot encoding de variables categóricas
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    if categorical_cols:
        print(f"\nAplicando one-hot encoding a {len(categorical_cols)} variables categóricas:")
        for col in categorical_cols:
            print(f"  - {col}: {X[col].nunique()} categorías")

        X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
        print(f"Shape después de encoding: {X.shape}")

    # Limpieza final de NaNs (importante: algunos features pueden tener todos NaN)
    print("\nLimpieza final de valores faltantes...")
    nan_counts_before = X.isna().sum().sum()

    # Imputar con 0 cualquier NaN restante (estrategia conservadora)
    X = X.fillna(0)

    print(f"  NaNs eliminados: {nan_counts_before:,}")
    print(f"  NaNs restantes: {X.isna().sum().sum()}")

    # Split estratificado train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y  # Importante: mantener proporción de clases
    )

    print(f"\nSplit completado:")
    print(f"  Train: X={X_train.shape}, y={y_train.shape}")
    print(f"  Test:  X={X_test.shape}, y={y_test.shape}")

    print(f"\nDistribución train: {y_train.value_counts().to_dict()}")
    print(f"Distribución test:  {y_test.value_counts().to_dict()}")

    return X_train, X_test, y_train, y_test


def prepare_regression_data(
    df: pd.DataFrame,
    target_col: str = 'systolic_bp',
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Prepara datos para modelado de regresión.

    Args:
        df: DataFrame con features y target
        target_col: Columna objetivo para regresión (por defecto: systolic_bp)
        test_size: Proporción del conjunto de test
        random_state: Semilla para reproducibilidad

    Returns:
        Tupla con (X_train, X_test, y_train, y_test)
    """
    print("\n" + "=" * 80)
    print(f"PREPARACIÓN PARA REGRESIÓN (target: {target_col})")
    print("=" * 80)

    # Filtrar solo registros con target disponible
    df_reg = df.dropna(subset=[target_col]).copy()
    print(f"\nRegistros con {target_col} disponible: {len(df_reg):,}")

    # OPCIÓN 1: Filtrar solo datos REALES de presión arterial (no imputados)
    if ('bp' in target_col or 'pressure' in target_col):
        imputation_flags = ['systolic_bp_was_imputed', 'diastolic_bp_was_imputed']
        available_flags = [flag for flag in imputation_flags if flag in df_reg.columns]

        if available_flags:
            print(f"\n🔬 APLICANDO FILTRO: Solo datos REALES de presión arterial")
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
                print(f"   ⚠️  ADVERTENCIA: Sample size pequeño (<1000 registros)")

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
        print(f"\n⚠️  Excluyendo variables de presión arterial para evitar data leakage")

    elif 'bmi' in target_col.lower():
        # No usar BMI ni variables derivadas como features
        exclude_cols.extend([
            'bmi', 'bmi_category', 'is_obese',
            'bmi_age_interaction',  # Interacción que usa BMI
            'waist_height_ratio'  # Derivada de medidas corporales
        ])
        print(f"\n⚠️  Excluyendo variables de BMI para evitar data leakage")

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
        random_state=random_state,
        shuffle=True
    )

    print(f"\nSplit completado:")
    print(f"  Train: X={X_train.shape}, y={y_train.shape}")
    print(f"  Test:  X={X_test.shape}, y={y_test.shape}")

    return X_train, X_test, y_train, y_test


def prepare_clustering_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepara datos para modelado de clustering.

    Para clustering, usamos TODO el dataset primario (incluyendo registros sin target)
    ya que es un método no supervisado.

    Args:
        df: DataFrame completo (puede incluir registros sin target)

    Returns:
        DataFrame con features preparados para clustering
    """
    print("\n" + "=" * 80)
    print("PREPARACIÓN PARA CLUSTERING")
    print("=" * 80)

    # Excluir columnas que no son features
    exclude_cols = ['has_heart_disease', 'dataset_source']

    feature_cols = [col for col in df.columns if col not in exclude_cols]
    X = df[feature_cols].copy()

    print(f"\nShape inicial: {X.shape}")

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

    print(f"\nDatos preparados para clustering: {X.shape}")

    return X
