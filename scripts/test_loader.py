"""Test dataset loader"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.csv_dataset_loader import load_prepared_datasets

print('Testing dataset loader...\n')

datasets = load_prepared_datasets('data/raw')

print(f'\nLoaded {len(datasets)} datasets:')
for name, df in datasets.items():
    print(f'  {name}: {len(df):,} samples')
    if len(df) > 0:
        print(f'    Sources: {df["source_dataset"].unique()}')
