import pandas as pd
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from data_loader import load_data, preprocess_data

def train_tfidf_model(data_path, model_dir):
    """
    Trains a TF-IDF + Logistic Regression model and saves artifacts.
    """
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
        
    print("Loading data...")
    df = load_data(data_path)
    df = preprocess_data(df)
    
    X = df['text']
    y = df['fraudulent']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Vectorizing (TF-IDF)...")
    tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    
    print("Training Logistic Regression...")
    lr = LogisticRegression(class_weight='balanced', max_iter=1000)
    lr.fit(X_train_tfidf, y_train)
    
    # Evaluate
    y_pred = lr.predict(X_test_tfidf)
    print("Model Evaluation:")
    print(classification_report(y_test, y_pred))
    
    # Save models
    print("Saving models...")
    with open(os.path.join(model_dir, 'tfidf_vectorizer.pkl'), 'wb') as f:
        pickle.dump(tfidf, f)
        
    with open(os.path.join(model_dir, 'lr_model_tfidf.pkl'), 'wb') as f:
        pickle.dump(lr, f)
        
    print("Done.")

if __name__ == "__main__":
    # Use robust path finding
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/processed_labeled_dataset_without_encoding.csv')
    model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../models')
    
    try:
        train_tfidf_model(data_path, model_dir)
    except Exception as e:
        print(f"Error: {e}")
