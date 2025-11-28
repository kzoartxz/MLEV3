"""
Este script ejecuta la etapa 'build_primary' del pipeline DVC.

Carga todos los datasets intermedios (5 datasets), los integra en un único
dataset primario con un schema unificado, y guarda el resultado en el
directorio 'data/03_primary'.

Datasets integrados:
1. Cardio (68k registros) - Variables clínicas detalladas
2. GEAD 2020 (320k registros) - Encuesta CDC BRFSS 2020
3. GEAD 2022 sin nans (246k registros) - Encuesta CDC BRFSS 2022
4. GEAD 2022 con nans (445k registros) - Encuesta CDC BRFSS 2022 completa
5. Smoking/Drinking (991k registros) - Datos de screening de salud

Total: ~2 millones de registros
"""
import pandas as pd
import numpy as np
from pathlib import Path

# --- Definición del Schema Primario ---
# Define el schema objetivo para el dataset primario unificado.
# Se incluyen variables comunes y específicas de cada fuente.
PRIMARY_SCHEMA = {
    # Demografía
    "age_years": "int",
    "sex": "category",

    # Antropometría
    "height_cm": "float",
    "weight_kg": "float",
    "bmi": "float",
    "waistline_cm": "float",           # Solo disponible en Smoking/Drinking

    # Presión arterial
    "systolic_bp": "float",
    "diastolic_bp": "float",

    # Lípidos y colesterol
    "cholesterol_category": "category", # 1: normal, 2: above normal, 3: well above normal (Cardio)
    "total_cholesterol": "float",       # mg/dL (Smoking/Drinking)
    "hdl_cholesterol": "float",         # mg/dL (Smoking/Drinking)
    "ldl_cholesterol": "float",         # mg/dL (Smoking/Drinking)
    "triglycerides": "float",           # mg/dL (Smoking/Drinking)

    # Glucosa y metabolismo
    "glucose_category": "category",     # 1: normal, 2: above normal, 3: well above normal (Cardio)
    "blood_sugar": "float",             # mg/dL (Smoking/Drinking)

    # Hábitos de vida
    "is_smoker": "category",            # 0: No, 1: Yes
    "drinks_alcohol": "category",       # 0: No, 1: Yes
    "is_active": "category",            # 0: No, 1: Yes (actividad física)

    # Salud general
    "general_health": "category",       # Excellent, Very good, Good, Fair, Poor (GEAD)
    "sleep_hours": "float",             # Horas de sueño promedio (GEAD)

    # Condiciones médicas adicionales
    "has_diabetes": "category",         # 0: No, 1: Yes (GEAD)
    "has_stroke": "category",           # 0: No, 1: Yes (GEAD)

    # Variable objetivo
    "has_heart_disease": "int",         # Target: 0: No, 1: Yes

    # Metadata
    "dataset_source": "category",       # Fuente del registro
}


def process_cardio_for_primary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforma el dataset Cardio al schema primario.

    Args:
        df: DataFrame del dataset Cardio con variables clínicas

    Returns:
        DataFrame transformado al schema primario
    """
    # Mapeo de columnas al schema primario
    primary_df = pd.DataFrame()

    # Demografía
    primary_df["age_years"] = df["age_years"]
    primary_df["sex"] = df["gender"].replace({1: "female", 2: "male"})

    # Antropometría
    primary_df["height_cm"] = df["height"]
    primary_df["weight_kg"] = df["weight"]
    primary_df["bmi"] = df["bmi"]
    primary_df["waistline_cm"] = np.nan  # No disponible en Cardio

    # Presión arterial
    primary_df["systolic_bp"] = df["ap_hi"]
    primary_df["diastolic_bp"] = df["ap_lo"]

    # Lípidos (solo categoría disponible en Cardio)
    primary_df["cholesterol_category"] = df["cholesterol"]
    primary_df["total_cholesterol"] = np.nan
    primary_df["hdl_cholesterol"] = np.nan
    primary_df["ldl_cholesterol"] = np.nan
    primary_df["triglycerides"] = np.nan

    # Glucosa (solo categoría disponible en Cardio)
    primary_df["glucose_category"] = df["gluc"]
    primary_df["blood_sugar"] = np.nan

    # Hábitos de vida
    primary_df["is_smoker"] = df["smoke"]
    primary_df["drinks_alcohol"] = df["alco"]
    primary_df["is_active"] = df["active"]

    # Salud general
    primary_df["general_health"] = np.nan  # No disponible en Cardio
    primary_df["sleep_hours"] = np.nan

    # Condiciones médicas
    primary_df["has_diabetes"] = np.nan  # No disponible en Cardio
    primary_df["has_stroke"] = np.nan

    # Variable objetivo
    primary_df["has_heart_disease"] = df["cardio"]

    # Metadata
    primary_df["dataset_source"] = "cardio"

    return primary_df

def process_gead_2020_for_primary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforma el dataset GEAD 2020 al schema primario.

    Args:
        df: DataFrame del dataset GEAD 2020

    Returns:
        DataFrame transformado al schema primario
    """
    primary_df = pd.DataFrame()

    # Demografía
    # Extraer edad del rango categórico (tomar límite inferior)
    age_str = df['age_category'].str.extract(r'(\d+)')[0]
    primary_df["age_years"] = pd.to_numeric(age_str, errors='coerce')
    primary_df["sex"] = df["sex"].str.lower()

    # Antropometría
    primary_df["height_cm"] = np.nan  # No disponible en GEAD 2020
    primary_df["weight_kg"] = np.nan
    primary_df["bmi"] = df["bmi"]
    primary_df["waistline_cm"] = np.nan

    # Presión arterial - No disponible en GEAD 2020
    primary_df["systolic_bp"] = np.nan
    primary_df["diastolic_bp"] = np.nan

    # Lípidos - No disponible en GEAD 2020
    primary_df["cholesterol_category"] = np.nan
    primary_df["total_cholesterol"] = np.nan
    primary_df["hdl_cholesterol"] = np.nan
    primary_df["ldl_cholesterol"] = np.nan
    primary_df["triglycerides"] = np.nan

    # Glucosa - No disponible en GEAD 2020
    primary_df["glucose_category"] = np.nan
    primary_df["blood_sugar"] = np.nan

    # Hábitos de vida
    yes_no_map = {"Yes": 1, "No": 0}
    primary_df["is_smoker"] = df["smoking"].map(yes_no_map)
    primary_df["drinks_alcohol"] = df["alcohol_drinking"].map(yes_no_map)
    primary_df["is_active"] = df["physical_activity"].map(yes_no_map)

    # Salud general
    primary_df["general_health"] = df["gen_health"]
    primary_df["sleep_hours"] = df["sleep_time"]

    # Condiciones médicas
    primary_df["has_diabetes"] = df["diabetic"].apply(
        lambda x: 1 if x in ["Yes", "Yes (during pregnancy)"] else 0
    )
    primary_df["has_stroke"] = df["stroke"].map(yes_no_map)

    # Variable objetivo
    primary_df["has_heart_disease"] = df["heart_disease"].map(yes_no_map)

    # Metadata
    primary_df["dataset_source"] = "gead_2020"

    return primary_df


def process_gead_2022_for_primary(df: pd.DataFrame, dataset_name: str = "gead_2022") -> pd.DataFrame:
    """
    Transforma el dataset GEAD 2022 al schema primario.
    Funciona tanto para la versión con NaNs como sin NaNs.

    Args:
        df: DataFrame del dataset GEAD 2022
        dataset_name: Nombre del dataset para metadata

    Returns:
        DataFrame transformado al schema primario
    """
    primary_df = pd.DataFrame()

    # Demografía
    # Extraer edad del rango categórico (tomar límite inferior)
    age_str = df['age_category'].str.extract(r'(\d+)')[0]
    primary_df["age_years"] = pd.to_numeric(age_str, errors='coerce')
    primary_df["sex"] = df["sex"].str.lower()

    # Antropometría
    primary_df["height_cm"] = df["height_in_meters"] * 100
    primary_df["weight_kg"] = df["weight_in_kilograms"]
    primary_df["bmi"] = df["bmi"]
    primary_df["waistline_cm"] = np.nan

    # Presión arterial - No disponible en GEAD 2022
    primary_df["systolic_bp"] = np.nan
    primary_df["diastolic_bp"] = np.nan

    # Lípidos - No disponible en GEAD 2022
    primary_df["cholesterol_category"] = np.nan
    primary_df["total_cholesterol"] = np.nan
    primary_df["hdl_cholesterol"] = np.nan
    primary_df["ldl_cholesterol"] = np.nan
    primary_df["triglycerides"] = np.nan

    # Glucosa - No disponible en GEAD 2022
    primary_df["glucose_category"] = np.nan
    primary_df["blood_sugar"] = np.nan

    # Hábitos de vida
    yes_no_map = {"Yes": 1, "No": 0}
    primary_df["is_smoker"] = df["smoker_status"].apply(
        lambda x: 0 if x == "Never smoked" else 1
    )
    primary_df["drinks_alcohol"] = df["alcohol_drinkers"].map(yes_no_map)
    primary_df["is_active"] = df["physical_activities"].map(yes_no_map)

    # Salud general
    primary_df["general_health"] = df["general_health"]
    primary_df["sleep_hours"] = df["sleep_hours"]

    # Condiciones médicas
    primary_df["has_diabetes"] = df["had_diabetes"].apply(
        lambda x: 1 if x in ["Yes", "Yes, but only during pregnancy (female)"] else 0
    )
    primary_df["has_stroke"] = df["had_stroke"].map(yes_no_map)

    # Variable objetivo
    primary_df["has_heart_disease"] = df["had_heart_attack"].map(yes_no_map)

    # Metadata
    primary_df["dataset_source"] = dataset_name

    return primary_df


def process_smoking_drinking_for_primary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforma el dataset Smoking/Drinking al schema primario.

    Args:
        df: DataFrame del dataset Smoking/Drinking con datos de laboratorio

    Returns:
        DataFrame transformado al schema primario
    """
    primary_df = pd.DataFrame()

    # Demografía
    primary_df["age"] = df["age"]
    # Convertir edad de años a años (está en formato 5-year ranges, tomamos el valor)
    primary_df["age_years"] = df["age"] // 5 * 5  # Aproximación
    primary_df["sex"] = df["sex"].replace({"Male": "male", "Female": "female"})

    # Antropometría
    primary_df["height_cm"] = df["height"]
    primary_df["weight_kg"] = df["weight"]
    # Calcular BMI si no está disponible
    primary_df["bmi"] = df["weight"] / ((df["height"] / 100) ** 2)
    primary_df["waistline_cm"] = df["waistline"]

    # Presión arterial
    primary_df["systolic_bp"] = df["sbp"]
    primary_df["diastolic_bp"] = df["dbp"]

    # Lípidos (valores de laboratorio)
    primary_df["cholesterol_category"] = np.nan  # No hay categoría
    primary_df["total_cholesterol"] = df["tot_chole"]
    primary_df["hdl_cholesterol"] = df["hdl_chole"]
    primary_df["ldl_cholesterol"] = df["ldl_chole"]
    primary_df["triglycerides"] = df["triglyceride"]

    # Glucosa
    primary_df["glucose_category"] = np.nan  # No hay categoría
    primary_df["blood_sugar"] = df["blds"]

    # Hábitos de vida
    primary_df["is_smoker"] = df["smk_stat_type_cd"].apply(
        lambda x: 0 if x == 1 else 1  # 1 = Never smoked
    )
    primary_df["drinks_alcohol"] = df["drk_yn"].map({"N": 0, "Y": 1})
    primary_df["is_active"] = np.nan  # No disponible

    # Salud general
    primary_df["general_health"] = np.nan
    primary_df["sleep_hours"] = np.nan

    # Condiciones médicas
    primary_df["has_diabetes"] = np.nan
    primary_df["has_stroke"] = np.nan

    # Variable objetivo - inferir de condiciones clínicas
    # Como no hay un target directo, lo dejamos en NaN
    # Se puede inferir después usando condiciones clínicas
    primary_df["has_heart_disease"] = np.nan

    # Metadata
    primary_df["dataset_source"] = "smoking_drinking"

    # Eliminar columna temporal 'age'
    primary_df = primary_df.drop(columns=["age"])

    return primary_df

def run():
    """
    Función principal de ejecución del script.

    Carga los 5 datasets intermedios, los transforma al schema primario,
    y los concatena en un único dataset maestro.
    """
    print("=" * 80)
    print("ETAPA: BUILD PRIMARY - INTEGRACIÓN DE 5 DATASETS")
    print("=" * 80)

    intermediate_dir = Path("data") / "02_intermediate"
    output_dir = Path("data") / "03_primary"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ===== CARGA DE DATASETS INTERMEDIOS =====
    print("\n[1/6] Cargando datasets intermedios...")

    print("  ├─ Cargando Cardio...")
    cardio_df = pd.read_parquet(intermediate_dir / "cardio.parquet")
    print(f"     └─ Shape: {cardio_df.shape}")

    print("  ├─ Cargando GEAD 2020...")
    gead_2020_df = pd.read_parquet(intermediate_dir / "heart_2020_cleaned_harmonized.parquet")
    print(f"     └─ Shape: {gead_2020_df.shape}")

    print("  ├─ Cargando GEAD 2022 (sin nans)...")
    gead_2022_no_nans_df = pd.read_parquet(intermediate_dir / "heart_2022_no_nans_harmonized.parquet")
    print(f"     └─ Shape: {gead_2022_no_nans_df.shape}")

    print("  ├─ Cargando GEAD 2022 (con nans)...")
    gead_2022_with_nans_df = pd.read_parquet(intermediate_dir / "heart_2022_with_nans_harmonized.parquet")
    print(f"     └─ Shape: {gead_2022_with_nans_df.shape}")

    print("  └─ Cargando Smoking/Drinking...")
    smoking_df = pd.read_parquet(intermediate_dir / "smoking_drinking.parquet")
    print(f"     └─ Shape: {smoking_df.shape}")

    # ===== TRANSFORMACIÓN A SCHEMA PRIMARIO =====
    print("\n[2/6] Transformando cada dataset al schema primario...")

    print("  ├─ Procesando Cardio...")
    primary_cardio = process_cardio_for_primary(cardio_df)
    print(f"     └─ Transformado: {primary_cardio.shape}")

    print("  ├─ Procesando GEAD 2020...")
    primary_gead_2020 = process_gead_2020_for_primary(gead_2020_df)
    print(f"     └─ Transformado: {primary_gead_2020.shape}")

    print("  ├─ Procesando GEAD 2022 (sin nans)...")
    primary_gead_2022_no_nans = process_gead_2022_for_primary(
        gead_2022_no_nans_df,
        dataset_name="gead_2022_no_nans"
    )
    print(f"     └─ Transformado: {primary_gead_2022_no_nans.shape}")

    print("  ├─ Procesando GEAD 2022 (con nans)...")
    primary_gead_2022_with_nans = process_gead_2022_for_primary(
        gead_2022_with_nans_df,
        dataset_name="gead_2022_with_nans"
    )
    print(f"     └─ Transformado: {primary_gead_2022_with_nans.shape}")

    print("  └─ Procesando Smoking/Drinking...")
    primary_smoking = process_smoking_drinking_for_primary(smoking_df)
    print(f"     └─ Transformado: {primary_smoking.shape}")

    # ===== CONCATENACIÓN =====
    print("\n[3/6] Concatenando todos los datasets...")

    primary_df = pd.concat(
        [
            primary_cardio,
            primary_gead_2020,
            primary_gead_2022_no_nans,
            primary_gead_2022_with_nans,
            primary_smoking,
        ],
        ignore_index=True,
    )
    print(f"  └─ Dataset unificado: {primary_df.shape}")

    # ===== TYPE CASTING =====
    print("\n[4/6] Aplicando tipos de datos según schema...")

    for col, dtype in PRIMARY_SCHEMA.items():
        if col in primary_df.columns:
            if dtype == "category":
                primary_df[col] = primary_df[col].astype("category")
            elif dtype == "int":
                primary_df[col] = pd.to_numeric(primary_df[col], errors='coerce').astype("Int64")
            elif dtype == "float":
                primary_df[col] = pd.to_numeric(primary_df[col], errors='coerce')

    # ===== GUARDADO =====
    print("\n[5/6] Guardando dataset primario...")
    output_path = output_dir / "primary_dataset.parquet"
    primary_df.to_parquet(output_path, index=False)
    print(f"  └─ Guardado en: {output_path}")

    # ===== RESUMEN =====
    print("\n[6/6] Resumen del dataset primario:")
    print(f"  ├─ Shape: {primary_df.shape}")
    print(f"  ├─ Columnas: {len(primary_df.columns)}")
    print(f"  ├─ Registros por fuente:")
    print(primary_df["dataset_source"].value_counts().to_string(header=False).replace("\n", "\n  │    "))
    print(f"  ├─ Valores faltantes en target (has_heart_disease): {primary_df['has_heart_disease'].isna().sum():,}")
    print(f"  └─ Target distribution (excluyendo NaNs):")
    target_counts = primary_df['has_heart_disease'].value_counts()
    for val, count in target_counts.items():
        pct = count / len(primary_df.dropna(subset=['has_heart_disease'])) * 100
        print(f"       {'└─' if val == target_counts.index[-1] else '├─'} {val}: {count:,} ({pct:.1f}%)")

    print("\n" + "=" * 80)
    print("✓ ETAPA BUILD PRIMARY COMPLETADA EXITOSAMENTE")
    print("=" * 80)


if __name__ == "__main__":
    run()
