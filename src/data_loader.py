import pandas as pd
import numpy as np
import os

def load_data(filepath):
    """
    Loads the dataset from the specified filepath.
    Expected dataset: Kaggle 'Real or Fake Job Posting Prediction' (fake_job_postings.csv)
    """
    if not os.path.exists(filepath):
        # Try to find it relative to the script if absolute path fails
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # Check if we are in src/ or root
        possible_paths = [
            os.path.join(script_dir, '../data/processed_labeled_dataset_without_encoding.csv'),
            os.path.join(script_dir, 'data/processed_labeled_dataset_without_encoding.csv'),
            os.path.abspath('data/processed_labeled_dataset_without_encoding.csv')
        ]
        
        found = False
        for path in possible_paths:
            if os.path.exists(path):
                filepath = path
                found = True
                break
        
        if not found:
            raise FileNotFoundError(f"Dataset not found. Searched in: {possible_paths}")
    
    df = pd.read_csv(filepath)
    return df

def preprocess_data(df):
    """
    Performs basic preprocessing:
    1. Drops rows with missing target variable 'fraudulent'.
    2. Fills missing values in text columns.
    3. Processes salary_range into min_salary and max_salary.
    4. Combines text columns into a single 'text' column.
    5. Adds a 'text_length' feature.
    """
    # Drop rows where target is missing
    if 'fraudulent' in df.columns:
        df = df.dropna(subset=['fraudulent'])
        df['fraudulent'] = df['fraudulent'].astype(int)
        
    # Drop rows with invalid job descriptions (containing '~^a')
    if 'job_description' in df.columns:
        # Convert to string first to handle potential non-string types
        df = df[~df['job_description'].astype(str).str.contains(r'~\^a', regex=True)]
    
    # Fill missing values with empty strings for text columns
    text_columns = ['job_title', 'company_profile', 'job_description', 'skills_desc', 'employment_type']
    for col in text_columns:
        if col in df.columns:
            df[col] = df[col].fillna('')
    
    # Process salary_range
    if 'salary_range' in df.columns:
        # Split salary_range into min and max (format: min-max)
        salary = df['salary_range'].str.split('-', expand=True)
        
        # Handle cases where split might not produce 2 columns or has invalid data
        if salary.shape[1] >= 2:
            df['min_salary'] = pd.to_numeric(salary[0], errors='coerce').fillna(0)
            df['max_salary'] = pd.to_numeric(salary[1], errors='coerce').fillna(0)
        else:
            df['min_salary'] = 0
            df['max_salary'] = 0
            
        # Create a binary flag for salary presence
        df['salary_specified'] = ((df['min_salary'] > 0) | (df['max_salary'] > 0)).astype(int)
    
    # Combine text columns for the model
    # Ensure columns exist before combining
    available_text_cols = [c for c in text_columns if c in df.columns]
    df['text'] = df[available_text_cols].apply(lambda x: ' '.join(x.astype(str)), axis=1)
    
    # Clean text (basic)
    df['text'] = df['text'].str.replace(r'\s+', ' ', regex=True).str.strip()
    
    # Add length feature for EDA
    df['text_length'] = df['text'].apply(len)
    
    return df

if __name__ == "__main__":
    # Test the loader
    # Default path assumption: running from project root or src/
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/processed_labeled_dataset_without_encoding.csv')
    
    try:
        print(f"Attempting to load data from: {os.path.abspath(data_path)}")
        df = load_data(data_path)
        df = preprocess_data(df)
        print(f"Data loaded successfully. Shape: {df.shape}")
        print("Class distribution:")
        print(df['fraudulent'].value_counts())
        
        if 'min_salary' in df.columns:
            print("\nSalary Statistics:")
            print(df[['min_salary', 'max_salary', 'salary_specified']].describe())
            
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure to place 'fake_job_postings.csv' in the 'data' folder!")
