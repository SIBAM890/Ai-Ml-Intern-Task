import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Load dataset
# Use absolute path to avoid ambiguity depending on where the script is run from
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, '..', 'winequality.csv')

try:
    df = pd.read_csv(csv_path)
except FileNotFoundError:
    print(f"Error: Could not find file at {csv_path}")
    print("Please ensure winequality.csv is in the parent directory of Task-1.")
    exit(1)

# Display structure
print("First 5 rows:")
print(df.head())

print("Last 5 rows:")
print(df.tail())

print("Random sample rows:")
print(df.sample(5))
