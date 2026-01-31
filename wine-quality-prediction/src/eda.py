import seaborn as sns
import matplotlib.pyplot as plt

def perform_eda(df):
    """
    Performs Exploratory Data Analysis on the DataFrame.
    """
    print("Column names:", df.columns.tolist())
    print("Shape (rows, columns):", df.shape)
    
    print("\nData types:")
    print(df.dtypes)
    
    print("\nSummary statistics:")
    print(df.describe())
    
    print("\nNull values per column:")
    print(df.isnull().sum())
    
    print("\nQuality Distribution:")
    quality_counts = df['quality'].value_counts()
    print(quality_counts)
    
    plt.figure(figsize=(8, 6))
    sns.countplot(x=df['quality'])
    plt.title("Wine Quality Distribution")
    plt.show()
