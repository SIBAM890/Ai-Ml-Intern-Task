import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, '..', 'winequality.csv')

try:
    df = pd.read_csv(csv_path)
except FileNotFoundError:
    print(f"Error: Could not find file at {csv_path}")
    print("Please ensure winequality.csv is in the parent directory of Task-8.")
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

# Scale the data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("X_train_scaled mean (should be close to 0):\n", np.mean(X_train_scaled, axis=0))
print("\nX_train_scaled std (should be close to 1):\n", np.std(X_train_scaled, axis=0))
print("\nFirst 5 rows of X_train_scaled:\n", X_train_scaled[:5])
