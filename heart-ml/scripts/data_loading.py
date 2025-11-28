"""
This module contains functions for loading the raw datasets from the 'data/01_raw/' directory.
"""
from pathlib import Path
from typing import Dict, List, Union

import pandas as pd

# Define base path to the data directory to avoid hardcoding paths in functions
RAW_DATA_PATH = Path(__file__).parent.parent / "data" / "01_raw"


def load_cardio_dataset(file_path: Union[str, Path] = None) -> pd.DataFrame:
    """
    Loads the cardio dataset ('cardio_data_processed.csv').

    Args:
        file_path (Union[str, Path], optional): Path to the dataset.
            Defaults to the path defined by RAW_DATA_PATH.

    Returns:
        pd.DataFrame: A pandas DataFrame containing the cardio data.
    """
    if file_path is None:
        file_path = RAW_DATA_PATH / "cardio_data_processed.csv"
    try:
        df = pd.read_csv(file_path)
        print(f"Successfully loaded {file_path.name}")
        return df
    except FileNotFoundError:
        print(f"Error: The file {file_path} was not found.")
        raise
    except Exception as e:
        print(f"An error occurred while loading {file_path}: {e}")
        raise


def load_gead_datasets(
    file_names: List[str] = None
) -> Dict[str, pd.DataFrame]:
    """
    Loads the GEAD datasets ('heart_2020_cleaned.csv', 'heart_2022_no_nans.csv', 'heart_2022_with_nans.csv').

    Args:
        file_names (List[str], optional): A list of filenames to load.
            Defaults to the three standard GEAD dataset files.

    Returns:
        Dict[str, pd.DataFrame]: A dictionary where keys are the dataset names (derived from filenames)
                                 and values are the corresponding pandas DataFrames.
    """
    if file_names is None:
        file_names = [
            "heart_2020_cleaned.csv",
            "heart_2022_no_nans.csv",
            "heart_2022_with_nans.csv",
        ]

    datasets = {}
    for file_name in file_names:
        file_path = RAW_DATA_PATH / file_name
        dataset_key = file_name.replace(".csv", "")
        try:
            df = pd.read_csv(file_path)
            datasets[dataset_key] = df
            print(f"Successfully loaded {file_name}")
        except FileNotFoundError:
            print(f"Error: The file {file_path} was not found.")
            # We continue to try loading the other files
        except Exception as e:
            print(f"An error occurred while loading {file_name}: {e}")

    if not datasets:
        raise RuntimeError("Failed to load any of the GEAD datasets.")

    return datasets


def load_smoking_drinking_dataset(file_path: Union[str, Path] = None) -> pd.DataFrame:
    """
    Loads the smoking and drinking dataset ('smoking_driking_dataset_Ver01.csv').
    Note the typo in the original filename 'driking'.

    Args:
        file_path (Union[str, Path], optional): Path to the dataset.
            Defaults to the path defined by RAW_DATA_PATH.

    Returns:
        pd.DataFrame: A pandas DataFrame containing the smoking and drinking data.
    """
    if file_path is None:
        file_path = RAW_DATA_PATH / "smoking_driking_dataset_Ver01.csv"
    try:
        df = pd.read_csv(file_path)
        print(f"Successfully loaded {file_path.name}")
        return df
    except FileNotFoundError:
        print(f"Error: The file {file_path} was not found.")
        raise
    except Exception as e:
        print(f"An error occurred while loading {file_path}: {e}")
        raise


if __name__ == "__main__":
    # Example of how to use the functions
    print("--- Loading Cardio Dataset ---")
    cardio_df = load_cardio_dataset()
    print("Shape:", cardio_df.shape)
    print("Info:")
    cardio_df.info()
    print("\nHead:")
    print(cardio_df.head())
    print("-" * 30)

    print("\n--- Loading GEAD Datasets ---")
    gead_dfs = load_gead_datasets()
    for name, df in gead_dfs.items():
        print(f"\n--- Dataset: {name} ---")
        print("Shape:", df.shape)
        print("Info:")
        df.info()
        print("\nHead:")
        print(df.head())
    print("-" * 30)


    print("\n--- Loading Smoking & Drinking Dataset ---")
    smoking_df = load_smoking_drinking_dataset()
    print("Shape:", smoking_df.shape)
    print("Info:")
    smoking_df.info()
    print("\nHead:")
    print(smoking_df.head())
    print("-" * 30)
