import torch
import pickle
import numpy as np
import os
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

class HybridFakeJobDetector:
    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load TF-IDF components
        try:
            with open(os.path.join(model_dir, 'tfidf_vectorizer.pkl'), 'rb') as f:
                self.tfidf = pickle.load(f)
            with open(os.path.join(model_dir, 'lr_model_tfidf.pkl'), 'rb') as f:
                self.lr_model = pickle.load(f)
            self.tfidf_ready = True
        except Exception as e:
            print(f"Warning: Could not load TF-IDF models: {e}")
            self.tfidf_ready = False

        # Load DistilBERT components
        base_path = os.path.join(model_dir, 'distilbert_fake_job_model')
        # Check for nested directory (common issue with zip extraction)
        nested_path = os.path.join(base_path, 'distilbert_fake_job_model')
        
        if os.path.exists(nested_path) and os.path.exists(os.path.join(nested_path, 'config.json')):
            distilbert_path = nested_path
        else:
            distilbert_path = base_path

        if os.path.exists(distilbert_path) and os.path.exists(os.path.join(distilbert_path, 'config.json')):
            print(f"Loading fine-tuned DistilBERT model from {distilbert_path}...")
            self.tokenizer = DistilBertTokenizer.from_pretrained(distilbert_path)
            self.bert_model = DistilBertForSequenceClassification.from_pretrained(distilbert_path)
        else:
            print("Warning: Fine-tuned DistilBERT model not found. Using base model (untrained).")
            self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
            self.bert_model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)
        
        self.bert_model.to(self.device)
        self.bert_model.eval()

    def predict(self, text):
        """
        Returns a dictionary with probabilities and the final label.
        Uses a soft voting ensemble (Average of TF-IDF/LR and DistilBERT).
        """
        results = {}
        
        # 1. TF-IDF + LR Prediction
        prob_lr = 0.5 # Default neutral
        if self.tfidf_ready:
            text_tfidf = self.tfidf.transform([text])
            prob_lr = self.lr_model.predict_proba(text_tfidf)[0][1] # Probability of class 1 (Fake)
            results['TF-IDF Probability'] = prob_lr
        
        # 2. DistilBERT Prediction
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.bert_model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            prob_bert = probs[0][1].item()
            results['DistilBERT Probability'] = prob_bert
            
        # 3. Hybrid (Ensemble)
        # Weighted average: You can adjust weights. Here we give equal weight.
        final_prob = (prob_lr + prob_bert) / 2
        
        results['Hybrid Probability'] = final_prob
        results['Prediction'] = "FAKE" if final_prob > 0.5 else "REAL"
        
        return results
