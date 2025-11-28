"""
This script executes the 'load_and_clean' stage of the DVC pipeline.

It loads the raw datasets, harmonizes column names to a consistent
snake_case format, and saves the processed DataFrames into the
'data/02_intermediate' directory as parquet files.
"""
import sys
from pathlib import Path

# Add the parent script directory to the Python path
sys.path.append(str(Path(__file__).parent))

from data_loading import (
    load_cardio_dataset,
    load_gead_datasets,
    load_smoking_drinking_dataset,
)
from data_understanding_gead import harmonize_column_names


def run():
    """Main execution function for the script."""
    print("--- Running Load and Clean Stage ---")

    # Define output directory
    output_dir = Path("data") / "02_intermediate"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Cardio Dataset
    cardio_df = load_cardio_dataset()
    # No harmonization needed, columns are mostly fine
    cardio_df.to_parquet(output_dir / "cardio.parquet", index=False)
    print("Saved cardio.parquet to intermediate.")

    # 2. Load GEAD Datasets
    gead_dfs = load_gead_datasets()
    for name, df in gead_dfs.items():
        harmonized_df = harmonize_column_names(df)
        output_path = output_dir / f"{name}_harmonized.parquet"
        harmonized_df.to_parquet(output_path, index=False)
        print(f"Saved {name}_harmonized.parquet to intermediate.")

    # 3. Load Smoking & Drinking Dataset
    smoking_df = load_smoking_drinking_dataset()
    # Clean column names
    smoking_df.columns = [col.lower().replace(" ", "_") for col in smoking_df.columns]
    smoking_df.to_parquet(output_dir / "smoking_drinking.parquet", index=False)
    print("Saved smoking_drinking.parquet to intermediate.")

    print("\n--- Load and Clean Stage Complete ---")


if __name__ == "__main__":
    run()
