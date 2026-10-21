
import pandas as pd
from src.load_data import load_panel, training_rows

# 1. Load the complete dataset
print("Loading panel...")
df = load_panel()

print("Full dataset shape:", df.shape)

# 2. Load usable training observations
train = training_rows(df)

print("Training dataset shape:", train.shape)

# 3. Load Wenya's selected 3,000 series
sample = pd.read_csv(
    "data/processed/chosen_series_3000.csv"
)

print("Selected series shape:", sample.shape)
print(sample.head())

# 4. Check how many unique series were selected
print(
    "Unique selected series:",
    sample[["store_nbr", "item_nbr"]]
    .drop_duplicates()
    .shape[0]
)
