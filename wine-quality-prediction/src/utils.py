import numpy as np
import os

def get_project_root():
    """Returns the root directory of the project."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def add_quality_label(df, threshold=7):
    """
    Adds a binary classification label based on quality score.
    
    Args:
        df (pd.DataFrame): Input DataFrame.
        threshold (int): Quality score threshold for 'good' wine (1).
        
    Returns:
        pd.DataFrame: DataFrame with 'quality_label' column.
    """
    df['quality_label'] = np.where(df['quality'] >= threshold, 1, 0)
    return df
