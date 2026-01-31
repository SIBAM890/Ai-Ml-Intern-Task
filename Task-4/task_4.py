import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Load dataset
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, '..', 'winequality.csv')

try:
    df = pd.read_csv(csv_path)
except FileNotFoundError:
    print(f"Error: Could not find file at {csv_path}")
    print("Please ensure winequality.csv is in the parent directory of Task-4.")
    exit(1)

print(df['quality'].value_counts())

sns.countplot(x=df['quality'])
plt.title("Wine Quality Distribution")
plt.show()
