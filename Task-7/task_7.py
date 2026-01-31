import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split

# Load dataset
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, '..', 'winequality.csv')

try:
    df = pd.read_csv(csv_path)
except FileNotFoundError:
    print(f"Error: Could not find file at {csv_path}")
    print("Please ensure winequality.csv is in the parent directory of Task-7.")
    exit(1)

# Add quality_label column
df['quality_label'] = np.where(df['quality'] >= 7, 1, 0)

# Create X and y
X = df.drop(['quality', 'quality_label'], axis=1)
y = df['quality_label']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)
